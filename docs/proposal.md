# Capstone Project Proposal

**Title:** Recognising Indian Dishes from Photos using Transfer Learning
**Student:** [Your name]  **Enrolment no.:** [Your ID]
**Course:** PG Certificate in Applied Data Science and AI (IIT Roorkee × CloudxLab)
**Date:** [Submission date]

---

## 1. Problem
Build a model that looks at a photo of Indian food and names the dish, out of 80 popular dishes such as biryani, dosa, jalebi and palak paneer.

## 2. Why it matters
- **Calorie and diet apps:** users could log a meal by taking a photo instead of typing.
- **Restaurants and food delivery:** menu photos could be tagged automatically.
- **Tourists:** they could find out what an unfamiliar dish is.
- **Harder than it looks:** many Indian dishes look alike (gulab jamun vs kala jamun, jalebi vs imarti, different dals and curries), which makes this a real test for an image model.

## 3. Dataset
- **Source:** Kaggle, "Indian Food Images Dataset". Link: https://www.kaggle.com/datasets/iamsouravbanerjee/indian-food-images-dataset
- **Size:** 4,000 photos across 80 dishes. After removing copied photos, 3,408 different photos are left, 27 to 49 per dish.
- **Cleaning:** photos were compared by a picture fingerprint and by a MobileNetV2 look-alike score. 1,117 of the 4,000 had at least one copy. One of each was kept, and photos filed under two dish names were dropped.
- **Labels:** each photo sits in a folder named after its dish.
- **Split:** 70% training, 15% validation, 15% test (2,385 / 511 / 512 photos). The split is stratified, so every dish appears in each part in the same proportion.

## 4. Approach
**Preparing the photos**
- Resize every photo to 224 × 224 pixels and scale the pixel values to the range MobileNetV2 expects.
- Apply random flips, small rotations and zoom to the training photos only (augmentation), so the model sees more variety.
- Keep colours unchanged, because colour helps tell dishes apart.

**Four models, compared on the same test photos**
1. **Baseline CNN built from scratch:** a small convolutional network. This shows how well a model does with no prior knowledge.
2. **Transfer learning:** MobileNetV2 pre-trained on ImageNet, with its base frozen and a new 80-dish output layer trained on top.
3. **Fine-tuning:** unfreeze the top layers of MobileNetV2 and train them with a very small learning rate.
4. **A stronger frozen backbone:** EfficientNet-B3, pre-trained on ImageNet, frozen, with the same kind of 80-dish output layer. It was picked after testing 4 backbones on the validation photos (EfficientNet-B3 53.6%, EfficientNetV2-B0 53.6%, ConvNeXt-Tiny 49.5%, MobileNetV2 46.2%). The top two tied; EfficientNet-B3 was also just ahead in the first round, so it was kept.

**Training setup:** categorical cross-entropy loss (sparse version, labels stored as 0–79), the Adam optimizer, dropout, and early stopping on validation loss.

## 5. How success will be measured
- **Accuracy** on the held-out test set: how often the first guess is right.
- **Top-5 accuracy**, because many dishes look alike.
- **Precision, recall and F1 for each dish**, to find the hard dishes. The average over all 80 dishes (macro F1) counts every dish equally, which matters because dishes have 27 to 49 photos each.
- **Confusion matrix and error analysis**, to see which dishes get mixed up and why.
- **Goal:** transfer learning should clearly beat the baseline. Starting target: 70% top-1 test accuracy. Result: 53.3% top-1 and 82.2% top-5 (see section 6).

## 6. Results so far
All 4 models were tested once on the same 512 hidden test photos. No photo found by the copy check is shared between training, validation and test.

| Model | Test accuracy | Top-5 accuracy | Macro F1 |
|---|---|---|---|
| Random guessing | 1.25% | 6.25% | |
| 1. Baseline CNN from scratch | 7.2% | 30.9% | 0.05 |
| 2. Transfer learning (MobileNetV2, frozen) | 46.9% | 78.9% | 0.45 |
| 3. Fine-tuned MobileNetV2 | 49.0% | 77.7% | 0.47 |
| **4. EfficientNet-B3, frozen (best)** | **53.3%** | **82.2%** | **0.52** |

**What this shows:**
- **Transfer learning works.** Borrowing a model trained on ImageNet took accuracy from 7% to 47%, more than 6 times better.
- **Fine-tuning gave no clear gain.** It got 11 more photos right out of 512, which could be luck. The model was already overfitting (about 95% on training photos vs 50% on validation).
- **A stronger backbone gave the best score.** EfficientNet-B3 reached 53.3%. The right dish is in its top 5 guesses 82.2% of the time.
- **The 70% target was not reached.** The main reason is the small data: about 30 training photos per dish. The model still overfits (about 98% train vs 52% validation).
- **Many mistakes are look-alike dishes:** basundi vs rabri, daal baati churma vs litti chokha, ledikeni vs gulab jamun. An earlier version scored 64.3%, but copies of some test photos were also in training. With the copies removed, 53.3% is the fairer number.

**Next steps to reach 70%+:** more photos per dish, stronger augmentation, and fine-tuning EfficientNet-B3 on a GPU.

## 7. Deliverables
- A Jupyter notebook covering data exploration, cleaning, preparation, the 4 models and evaluation (done).
- The saved final model (done: EfficientNet-B3).
- A results comparison table, training curves and a confusion matrix (done).
- Optional: a small Streamlit or Gradio demo that takes a photo and returns the top 3 dishes with confidence.
- A presentation for campus immersion.
- Code and results on GitHub: https://github.com/iamshantanubose/indian-food-classifier-capstone

## 8. Timeline
| Week | Work |
|---|---|
| Week 1 | Download, explore and clean the data, prepare and split it (done) |
| Week 2 | Baseline CNN; transfer learning with MobileNetV2 (done) |
| Week 3 | Fine-tuning, a stronger backbone, evaluation and error analysis (done) |
| Week 4 | Demo (optional) and presentation slides |

## 9. Tools
Python, TensorFlow / Keras, NumPy, Matplotlib, scikit-learn, Jupyter. Trained on a MacBook (Apple M3 chip, CPU only); all 4 models took about 70 minutes.

## 10. Risks and how they were handled
| Risk | Plan |
|---|---|
| Few photos per dish, so overfitting | Transfer learning, augmentation, dropout, early stopping. Overfitting is still the main limit. |
| Look-alike dishes | Report top-5 accuracy and analyse the confusion matrix |
| The model always picks one of the 80 dishes, even for unknown food | Shows a "not sure" message when confidence is below 40% |
