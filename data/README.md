# Data

The vocal fold images are available under a data use agreement (email kmatton@mit.edu). They are not included in this repository. Place them in a directory with one sub-directory per severity class and set the environment variable ``PVH_DATA_DIR`` to that directory (or pass ``dataset.data_path=...``):

```
$PVH_DATA_DIR/Normal/Normal_001_Ad.png
$PVH_DATA_DIR/Mild/Mild_001_Ad.png
$PVH_DATA_DIR/Moderate/Moderate_001_Ad.png
$PVH_DATA_DIR/Severe/Severe_001_Ad.png
...
```

Each subject has an id of the form ``<Severity>_<nnn>``, where ``<Severity>`` is the mode of the clinician ratings. The suffix ``_Ad`` denotes the adducted (closed) image used in the paper; ``_Ab`` denotes the abducted (open) image of the same subject.

The code reads two kinds of label files from this directory (``dataset.label_dir``):

* ``label_df.csv``: one row per subject with the columns ``subject_id``, ``rater_0``, ``rater_1``, ``rater_2`` (integer severity ratings: 0 = Normal, 1 = Mild, 2 = Moderate, 3 = Severe) and ``consensus`` (the mode rating). The soft labels used by CE-Soft and OR-Soft are the empirical distribution of the rater columns.
* ``test_set_list.json``, ``test_set_list_fold_1.json``, ..., ``test_set_list_fold_4.json``: a JSON list of the subject ids in each of the five test folds (``dataset.test_id_file``). The remaining subjects are split into training and validation sets (80/20, stratified by ``consensus``) using the random seed of the run.
