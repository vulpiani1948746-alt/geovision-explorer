# data/

This folder is not versioned (see `.gitignore`), except for this file.

Expected structure:

```
data/
├── mms_vpr/            # MMS-VPR sample (download_dataset.py)
├── mms_reference/      # reference split (prepare_dataset.py)
├── mms_test/           # test split (prepare_dataset.py)
├── videos/             # our own videos (copy them here by hand)
└── frames/             # extracted frames (extract_frames.py)
```

Videos and frames may contain faces and licence plates: do not upload them to GitHub.
Share them within the group through Drive or similar.
