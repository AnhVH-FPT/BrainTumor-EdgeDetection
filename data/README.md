# Data

The images are not part of this repository. Download the four zip archives of
the brain tumor dataset by Jun Cheng from Figshare:

https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

and put them (zipped or extracted) in `data/raw/`. Then run, from the
repository root:

```bash
python scripts/prepare_dataset.py --raw data/raw --out data/images
python scripts/preprocess.py --images data/images --out data/edges
```

Resulting layout:

```
data/
  raw/       Figshare archives / <id>.mat files
  images/    index.csv + <class>/<id>.png   (original slices, uint8)
  edges/     index.csv + <class>/<id>.png   (256 x 256 Canny edge images) + timing.json
```

`index.csv` columns: `id, image, label, class_name, pid`, with
`label` 0 = meningioma, 1 = glioma, 2 = pituitary.
