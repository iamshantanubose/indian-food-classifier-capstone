# Indian Food Classifier

A model that looks at a photo of Indian food and names the dish, out of 80 dishes.

Capstone project for the PG Certificate in Applied Data Science and AI (IIT Roorkee × CloudxLab).

## The idea in 2 lines
A CNN built from zero does badly, because there are only about 43 different photos per dish.
Borrowing a model that already knows how to "see" (trained on ImageNet) does much better: 7% → 47% with MobileNetV2, and 53% with the bigger EfficientNet-B3.

## Data
[Indian Food Images Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/indian-food-images-dataset) on Kaggle: 4,000 photos, 80 dishes.

**Cleaning:** 1,117 of the photos had at least one copy (resized, cropped, or filed under two dish names). The notebook keeps one of each and drops photos that have two names. That leaves **3,408 different photos**, 27 to 49 per dish.

Split: 70% train, 15% validation, 15% test (2,385 / 511 / 512 photos; stratified, so every dish appears in each part).

## Models compared
| # | Model | What it is |
|---|---|---|
| 1 | Baseline CNN | Small CNN trained from scratch |
| 2 | Transfer learning | MobileNetV2 with a frozen base and a new 80-dish head |
| 3 | Fine-tuning | Top layers of MobileNetV2 unfrozen, very small learning rate |
| 4 | EfficientNet-B3 | A bigger, stronger frozen backbone with the same small 80-dish head |

## Results
Tested once on 512 hidden photos (15% of the data).

| Model | Test accuracy | Top-5 accuracy | Macro F1 | Training time |
|---|---|---|---|---|
| Random guessing | 1.25% | 6.25% | | |
| Baseline CNN (from scratch) | 7.2% | 30.9% | 0.05 | 47 min |
| Transfer learning (MobileNetV2, frozen) | 46.9% | 78.9% | 0.45 | 15 min |
| Fine-tuned (top 40 layers unlocked) | 49.0% | 77.7% | 0.47 | 6 min |
| **EfficientNet-B3 (frozen)** | **53.3%** | **82.2%** | **0.52** | 3 min |

- **Accuracy and top-5 are two scores for the same model.** Accuracy: the first guess must be right. Top-5: the right dish must be in its 5 best guesses.
- Transfer learning is **6× better** than the from-scratch CNN.
- Fine-tuning gave no clear gain: 11 more photos right out of 512, which could be luck. The model was already overfitting (about 95% on training photos vs 50% on validation).
- A stronger backbone (EfficientNet-B3) gave the best score: **53.3%**.
- Many mistakes are between look-alike dishes (basundi vs rabri, daal baati churma vs litti chokha, ledikeni vs gulab jamun).
- **Why not 64.3%?** An earlier version scored 64.3%, but copies of some test photos were also in training. With the copies removed, 53.3% is the fairer number.

Times are on an Apple M3 laptop CPU, no GPU.

![Confusion matrix](results/confusion_matrix.png)
![Right and wrong predictions](results/right_and_wrong.png)

## Files
| Path | What |
|---|---|
| `indian_food_classifier.ipynb` | The full project: data, cleaning, preparation, 4 models, evaluation |
| `results/` | Charts, the confusion matrix, the results table |
| `models/efficientnetb3.keras` | The best trained model (EfficientNet-B3) |
| `models/transfer_learning.keras` | The MobileNetV2 model |
| `models/classes.json` | The 80 dish names, in model order |
| `docs/proposal.md` | Project proposal |
| `slides/indian-food-classifier.pptx` | Presentation as PowerPoint (14 slides, with speaker notes) |
| `slides/index.html` | Presentation (10 slides). Open in a browser; arrow keys to move, F for full screen |

## How to run
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook indian_food_classifier.ipynb
```
The notebook downloads the dataset from Kaggle with `kagglehub`.
