MA-CIR Dataset Metadata
====================================

This directory contains metadata files used for evaluation in the MA-CIR benchmark.

1. macir_meta_full.json
    - The complete set of query triplets.
    - Each entry includes:
        reference_image, target_image, relative_caption,
        composition_type, condition_type.

2. image_ids.json
    - The full list of database image paths used during retrieval.
    - Includes both original and edited images.


3. Evaluation usage
    - "full": use the entire database (image_ids.json + macir_meta_full.json).
    - "full_splits": evaluate performance grouped by composition_type × condition_type.
    - "restricted": more restrict the candidate set.
        When running the "restricted" evaluation, use the corresponding split files:
            - add case:    image_ids_add.json,    macir_meta_add.json
            - remove case: image_ids_remove.json, macir_meta_remove.json
            - replace case:image_ids_replace.json,macir_meta_replace.json

