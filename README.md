# Steel Surface Defect Segmentation

A deep learning system that finds defects on steel surfaces, names the type, and marks the exact pixels each one covers.

**[Try the live app](https://steel-segmentation.streamlit.app/)** · [Deployment code](https://github.com/JEBAKUMAR2006/dl_model_deployment)

![Real defects in green beside the model's predictions in red](images/predictions.png)

*Left: the real defects. Right: what the model predicted.*

## Results

The leaderboard score went from **0.54** with my first U-Net to **0.72** with the final ensemble.

| Model | Validation | Public leaderboard |
| :--- | :---: | :---: |
| U-Net built from scratch | 0.5851 | 0.5412 |
| U-Net with MiT-B4 encoder | 0.7243 | 0.6926 |
| U-Net with ConvNeXt-Base encoder | 0.7396 | 0.7040 |
| **Final ensemble** | **0.7683** | **0.7229** |

**How it is scored:** 70% is how well the predicted area overlaps the real defect (Dice score), and 30% is how often the model correctly finds nothing on a clean surface.

The ensemble's cleaning settings were tuned on the validation set, so its validation score is slightly optimistic. The leaderboard score is the fairer one.

## The problem

Factories need to catch damaged steel before it ships. The model has to answer three questions for every image: is there a defect, which of the four types is it, and where exactly is it?

Two things make this hard:

- **Rare defects.** Of 11,393 images, 4,100 contain `defect_c`, but only 313 contain `defect_b`.
- **False alarms.** About half of the images have no defect at all, and marking something on them costs points.

## How it works

1. **Split.** 80% training and 20% validation, keeping the same mix of defects in both.
2. **Handle rare defects.** Rare types are shown to the model more often. `defect_b` images get 8 times the normal weight.
3. **Train.** Two U-Nets with pretrained encoders, MiT-B4 and ConvNeXt-Base. The loss is half binary cross-entropy and half Dice.
4. **Fix false alarms.** I ran each model on the clean training images, found the ones where it saw defects that weren't there, and trained it again with more weight on them (hard-negative mining).
5. **Combine.** Each model predicts on the image and three flipped copies, and the results are averaged. Then the models are blended: ConvNeXt 60%, MiT-B4 stage 2 28%, MiT-B4 stage 1 12%.
6. **Clean up.** Small spots and low-confidence predictions are removed, with separate settings for each defect type.

## What I learned

- **Pretrained encoders made the biggest difference.** They raised the leaderboard score by about 0.15.
- **Combining different models beat every single model.**
- **Not every defect is equally easy.** On validation, the Dice score is 0.80 for `defect_d` but only 0.49 for `defect_b`, the rarest type. More examples of it would be the next thing to try.

## Files

```text
├── dl-23f2004163-notebook-t32026.ipynb   Main notebook: data analysis, training, ensemble, submission
├── scratch-unet.ipynb                    My first U-Net, built layer by layer
├── images/predictions.png
└── README.md
```

The `milestone` branch has the earlier course milestones.

## Run it

Open the main notebook on Kaggle with the competition data attached and a GPU turned on. It also loads the scratch U-Net checkpoint, which `scratch-unet.ipynb` creates.

To try the model without training anything, use the [live app](https://steel-segmentation.streamlit.app/).

## Built with

PyTorch, segmentation-models-pytorch, timm, Albumentations, OpenCV, Weights & Biases, Streamlit

---

Made by **Jebakumar** as a deep learning project at IIT Madras. The dataset belongs to the Kaggle competition and is not included here.
