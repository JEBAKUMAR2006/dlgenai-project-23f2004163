# Industrial Surface Defect Detection (23f2004163)

Deep Learning project for multi-label steel surface defect segmentation (defect_a, defect_b, defect_c, defect_d) on 128 x 800 images.

## Notebooks

* **scratch-unet.ipynb** — Custom 5-level U-Net built from scratch and trained for 10 epochs with BCE + Dice loss.
* **dl-23f2004163-notebook-t32026.ipynb** — Final project notebook containing EDA, stratified data split, custom dataset & augmentation, Scratch U-Net checkpoint evaluation, MiT-B4 and ConvNeXt-Base Stage-1 & Stage-2 Hard-Negative training with W&B logging, full-resolution validation threshold grid search, 4-view TTA ensemble, and final submission generation.
* **milestone branch** — Contains dl-milestone-1.ipynb and dl-milestone-2.ipynb.

## Results

| Model | Validation Score | Public LB Score |
| :--- | :---: | :---: |
| Scratch U-Net | 0.58510 | 0.54120 |
| MiT-B4 U-Net | 0.72080 | 0.69263 |
| ConvNeXt-Base U-Net | 0.73962 | 0.70402 |
| Final Ensemble (ConvNeXt-Base + MiT-B4) | 0.76833 | 0.72292 |
