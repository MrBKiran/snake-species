"""Where the SnakeCLEF 2023 data lives and what its files are called."""

# The organisers' server. It refused connections (timeouts) when this project started in December 2026.
OFFICIAL_BASE_URL = "https://ptak.felk.cvut.cz/plants/plants/SnakeCLEF2023/"

METADATA_FILES = {
    "train_inat": "SnakeCLEF2023-TrainMetadata-iNat.csv",
    "train_hm": "SnakeCLEF2023-TrainMetadata-HM.csv",  # extra HerpMapper images for rare species
    "val": "SnakeCLEF2023-ValMetadata.csv",
}
REQUIRED_METADATA = ("train_inat",)  # the others are used when present

# Image archives on the official server, by group.
ARCHIVES = {
    "small": ("SnakeCLEF2023-train-small_size.tar.gz", "SnakeCLEF2023-val-small_size.tar.gz"),  # max side 240 px
    "medium": ("SnakeCLEF2023-train-medium_size.tar.gz", "SnakeCLEF2023-val-medium_size.tar.gz"),  # max side 500 px
    "hm": ("SnakeCLEF2023-trainHMP.tar.gz",),
}

# Community mirror on Kaggle, as checked in December 2026: 35 GB in 336k loose files, no archives. Files can
# be listed and downloaded one at a time without signing in. Compared with the official data it lacks the
# HerpMapper files, the full-size training images and the validation metadata. Its validation images (full
# size) are in SnakeCLEF2023-val-large_size/SnakeCLEF2023-large_size/, labelled only by their species folder.
KAGGLE_MIRROR = "raghvender/snakeclef2023hf"
KAGGLE_METADATA_FILES = (METADATA_FILES["train_inat"],)
# Folder of each training image size on the mirror: append a metadata image_path to get the file.
KAGGLE_IMAGE_ROOTS = {
    "small": "SnakeCLEF2023-train-small_size/SnakeCLEF2023-small_size",
    "medium": "SnakeCLEF2023-train-medium_size/SnakeCLEF2023-medium_size",
}

# Columns every metadata CSV must have (the training metadata also has "subset").
METADATA_COLUMNS = ("observation_id", "endemic", "binomial_name", "code", "image_path", "class_id")
