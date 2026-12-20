// One job per process. No ROS graph, publishers, hardware plugins or controller sockets.
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/trajectory_processing/iterative_time_parameterization.h>
#include <urdf_parser/urdf_parser.h>
#include <kdl_parser/kdl_parser.hpp>
#include <kdl/chainiksolverpos_lma.hpp>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>
#include <json/json.h>
#include <yaml-cpp/yaml.h>
#include <iostream>
#include <random>

namespace ob = ompl::base;
namespace og = ompl::geometric;
using Q = Eigen::Matrix<double,6,1>;
using Pose = Eigen::Isometry3d;
using Vec = Eigen::Vector3d;

template<int N> Eigen::Matrix<double,N,1> vectorOf(const Json::Value& x) {
    if (!x.isArray() || x.size()!=N) throw std::runtime_error("向量维度错误");
    Eigen::Matrix<double,N,1> v;
    for (int i=0;i<N;i++) {
        if (!x[i].isNumeric()) throw std::runtime_error("无效坐标");
        v[i]=x[i].asDouble();
    }
    if (!v.allFinite()) throw std::runtime_error("坐标非有限");
    return v;
}

Pose pose(const Json::Value& value) {
    Pose t=Pose::Identity();
    t.translation()=vectorOf<3>(value["p"]);
    Eigen::Quaterniond q(vectorOf<4>(value["q"]));
    if (std::abs(q.norm()-1)>1e-4) throw std::runtime_error("姿态无效");
    t.linear()=q.normalized().toRotationMatrix();
    return t;
}

Json::Value plan(const Json::Value& in) {
    auto urdf=urdf::parseURDF(in["urdf"].asString());
    auto srdf=std::make_shared<srdf::Model>();
    if (!urdf || !srdf->initFile(*urdf,"model/nova5_robot.srdf"))
        throw std::runtime_error("NOVA5 模型加载失败");
    auto model=std::make_shared<moveit::core::RobotModel>(urdf,srdf);
    auto group=model->getJointModelGroup("nova5_group");
    if (!group || group->getVariableCount()!=6) throw std::runtime_error("关节组不匹配");
    auto config=YAML::LoadFile("model/joint_limits.yaml")["joint_limits"];
    const Q vmax=vectorOf<6>(in["vmax"]);
    const Q amax=vectorOf<6>(in["amax"]);
    ob::RealVectorBounds limits(6);
    for (int i=0;i<6;i++) {
        std::string name="joint"+std::to_string(i+1);
        if (group->getVariableNames()[i]!=name || vmax[i]<=0 || amax[i]<=0) throw std::runtime_error("关节配置错误");
        auto joint=model->getJointModel(name);
        auto b=joint->getVariableBounds(name);
        b.max_velocity_=std::min(vmax[i],config[name]["max_velocity"].as<double>());
        b.min_velocity_=-b.max_velocity_;
        b.acceleration_bounded_=true;
        b.max_acceleration_=std::min(amax[i],config[name]["max_acceleration"].as<double>());
        b.min_acceleration_=-b.max_acceleration_;
        joint->setVariableBounds(name,b);
        limits.setLow(i,b.min_position_); limits.setHigh(i,b.max_position_);
    }
    planning_scene::PlanningScene scene(model);
    // The stock SRDF marks these pairs as never colliding for the *bare*
    // flange. Link6 now includes the wrist camera, gripper and carried item.
    auto& acm=scene.getAllowedCollisionMatrixNonConst();
    acm.setEntry("Link6","Link3",false);
    acm.setEntry("Link6","Link4",false);
    for (const auto& box : in["world"]) {
        auto d=vectorOf<3>(box["size"]);
        if (d.minCoeff()<=0.) throw std::runtime_error("碰撞体尺寸无效");
        scene.getWorldNonConst()->addToObject(box["name"].asString(),
            std::make_shared<shapes::Box>(d[0],d[1],d[2]),pose(box));
    }
    moveit::core::RobotState state(model);
    state.setToDefaultValues();
    auto valid=[&](const Q& q) {
        if (!q.allFinite()) return false;
        state.setJointGroupPositions(group,q.data());
        state.update();
        return state.satisfiesBounds(group) && !scene.isStateColliding(state,"nova5_group");
    };
    auto check=[&](const Q& q,std::string label) {
        if (valid(q)) return;
        if (!q.allFinite() || !state.satisfiesBounds(group)) throw std::runtime_error(label+"超出关节范围");
        collision_detection::CollisionRequest req;
        collision_detection::CollisionResult res;
        req.group_name="nova5_group"; req.contacts=true;
        scene.checkCollision(req,res,state);
        if (!res.contacts.empty()) {
            auto pair=res.contacts.begin()->first;
            label+="碰撞 "+pair.first+" / "+pair.second;
        }
        throw std::runtime_error(label);
    };
    Q start=vectorOf<6>(in["start"]), goal;
    check(start,"起点");
    if (in.isMember("tcp")) {
        auto target=pose(in["tcp"])*pose(in["offset"]).inverse();
        KDL::Tree tree;
        KDL::Chain chain;
        if (!kdl_parser::treeFromUrdfModel(*urdf,tree) || !tree.getChain("base_link","Link6",chain)
            || chain.getNrOfJoints()!=6) throw std::runtime_error("无法建立 NOVA5 运动链");
        KDL::ChainIkSolverPos_LMA solver(chain,1e-7,200);
        Eigen::Quaterniond rot(target.linear());
        const Vec p=target.translation();
        KDL::Frame frame(KDL::Rotation::Quaternion(rot.x(),rot.y(),rot.z(),rot.w()),KDL::Vector(p.x(),p.y(),p.z()));
        std::mt19937 rng(52);
        double best=1e9;
        for (int n=0;n<36;n++) {
            KDL::JntArray seed(6),out(6);
            seed.data=start;
            if (n) for (int i=0;i<6;i++)
                seed(i)=std::uniform_real_distribution<>(limits.low[i],limits.high[i])(rng);
            if (solver.CartToJnt(seed,frame,out)<0) continue;
            Q q=out.data;
            for (int i=0;i<6;i++) {
                q[i]=start[i]+std::remainder(q[i]-start[i],2*M_PI);
                if (q[i]<limits.low[i]) q[i]+=2*M_PI;
                else if (q[i]>limits.high[i]) q[i]-=2*M_PI;
            }
            if (!valid(q)) continue;
            const auto& fk=state.getGlobalLinkTransform("Link6");
            if ((fk.translation()-p).norm()>0.0002 || Eigen::Quaterniond(fk.linear()).angularDistance(rot)>.001) continue;
            double cost=(q-start).norm();
            if (cost<best) { best=cost; goal=q; }
            if (best<.3) break;
        }
        if (best==1e9) throw std::runtime_error("目标位姿无可用逆解，请检查范围、朝向及碰撞");
    } else goal=vectorOf<6>(in["goal"]);
    check(goal,"终点");

    auto space=std::make_shared<ob::RealVectorStateSpace>(6);
    space->setBounds(limits);
    space->setLongestValidSegmentFraction(.012/space->getMaximumExtent());
    og::SimpleSetup ss(space);
    auto read=[](const ob::State* s)->Q {
        return Eigen::Map<const Q>(s->as<ob::RealVectorStateSpace::StateType>()->values);
    };
    ss.setStateValidityChecker([&](const ob::State* x){return valid(read(x));});
    ob::ScopedState<> a(space), b(space);
    for (int i=0;i<6;i++) { a[i]=start[i]; b[i]=goal[i]; }
    ss.setStartAndGoalStates(a,b);
    ss.setPlanner(std::make_shared<og::RRTConnect>(ss.getSpaceInformation()));
    ss.setup();
    std::vector<Q> knots{start};
    // Prefer straight joint motion; invoke RRTConnect only for obstructed transfers.
    if (!ss.getSpaceInformation()->checkMotion(a.get(),b.get())) {
        if (ss.solve(1.5)!=ob::PlannerStatus::EXACT_SOLUTION)
            throw std::runtime_error("未找到完整无碰撞路径");
        ss.simplifySolution(.12);
        // Endpoints are already included here. A duplicated goal creates a
        // zero-duration segment and a spurious acceleration spike in IPTP.
        const auto& states=ss.getSolutionPath().getStates();
        for (size_t i=1;i+1<states.size();i++) knots.push_back(read(states[i]));
    }
    knots.push_back(goal);
    robot_trajectory::RobotTrajectory path(model,group);
    check(start,"起点");
    path.addSuffixWayPoint(state,0.);
    for (size_t i=1;i<knots.size();i++) {
        Q d=knots[i]-knots[i-1];
        if (d.norm()<1e-8 && i+1<knots.size()) continue;
        int count=std::max(2,int(std::ceil(d.norm()/.012)));
        for (int k=1;k<=count;k++) {
            check(knots[i-1]+d*(double(k)/count),"路径");
            path.addSuffixWayPoint(state,0.);
        }
    }
    trajectory_processing::IterativeParabolicTimeParameterization timing;
    if (!timing.computeTimeStamps(path)) throw std::runtime_error("轨迹时间计算失败");
    Json::Value result;
    // IPTP permits a small overshoot. Check segment slopes and their change
    // at the midpoint spacing, including the transitions to and from rest.
    // Uniform stretching keeps the complete collision-checked path intact.
    double time=0, stretch=1., previous_dt=0.;
    Q previous_speed=Q::Zero(), previous_position=start;
    for (size_t i=0;i<path.getWayPointCount();i++) {
        Q position;
        path.getWayPoint(i).copyJointGroupPositions(group,position.data());
        if (i) {
            const double dt=std::max(1e-5,path.getWayPointDurationFromPrevious(i));
            const Q speed=(position-previous_position)/dt;
            const Q acceleration=2.*(speed-previous_speed)/(dt+previous_dt);
            for (int j=0;j<6;j++) {
                const auto& bound=model->getVariableBounds(group->getVariableNames()[j]);
                stretch=std::max(stretch,std::abs(speed[j])/bound.max_velocity_);
                double peak=std::abs(acceleration[j]);
                if (i+1==path.getWayPointCount()) peak=std::max(peak,2.*std::abs(speed[j])/dt);
                stretch=std::max(stretch,std::sqrt(peak/bound.max_acceleration_));
            }
            previous_dt=dt;
            previous_speed=speed;
            previous_position=position;
            time+=dt;
        }
        Json::Value row; row.append(time);
        for (int j=0;j<6;j++) row.append(position[j]);
        result["samples"].append(row);
    }
    for (auto& row:result["samples"]) row[0]=row[0].asDouble()*stretch;
    result["detour"]=knots.size()>2;
    return result;
}

int main() {
    ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);
    try {
        Json::Value request;
        std::cin>>request;
        auto result=plan(request);
        Json::StreamWriterBuilder writer; writer["indentation"]="";
        std::cout<<Json::writeString(writer,result)<<std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        return 1;
    }
}
