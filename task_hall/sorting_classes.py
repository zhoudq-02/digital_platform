"""The five categories, in the order used by the real segmentation dataset."""

# Keyed by the exact training label. Values identify the UI label and USD asset.
CLASSES = {
    "bottle": ("瓶子", "Bottle"),
    "carton of milk": ("牛奶盒", "MilkCarton"),
    "cardboard shipping box": ("快递纸箱", "ShippingBox"),
    "potato chip bag": ("薯片袋", "ChipBag"),
    "crumpled tissue paper": ("纸团", "Tissue"),
}
