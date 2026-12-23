# WikiArt Artist Recognition

**Objective:** I built a deep learning model that recognises the artist behind a painting, from 23 candidates.

## Problem

Given only an image, name the artist. This is hard because many painters changed style over their career, some belong to the same movement, and the number of images per artist is uneven: the largest class has 3.94 times more images than the smallest.

## Data

A subset of WikiArt with 23 artists: 10,664 training, 1,323 validation and 1,353 test images. The full collection is available as the [WikiArt Dataset (Refined)](https://github.com/cs-chan/ArtGAN/tree/master/WikiArt%20Dataset), for non commercial research only. No artworks are stored here, and notebook outputs that displayed them were cleared.

## Approach

I added one technique at a time, measured it on validation data and kept what helped. I used the test set once, at the end.

1. I compared ResNet50 and EfficientNetB0, both pretrained.
2. I fine tuned the top layers and added label smoothing.
3. I tried channel attention, focal loss, hyperparameter tuning and weight averaging.
4. I added a second model that looks again at artists who are often confused.
5. I averaged predictions over several views of each image.

## Results

| Model, on the test set | Accuracy | Macro F1 |
|---|---|---|
| Best single model | 0.776 | 0.759 |
| Two stage model with averaged views | 0.800 | 0.782 |

![F1 score after each added technique](figures/f1_by_technique.png)

*Validation F1 as techniques are added. Fine tuning (+2.26 points of accuracy) and averaged views (+1.36 points) helped most.*

![F1 score per artist](figures/f1_by_artist.png)

*Validation F1 per artist for the best single model. Artists with one clear style are the easiest.*

![Confusion matrix of the best single model](figures/confusion_matrix.png)

*Mistakes follow style: Salvador Dalí is most often taken for Pablo Picasso or Nicholas Roerich.*

On the test set, I found that Ivan Aivazovsky was the easiest artist (F1 0.99) and Salvador Dalí the hardest (F1 0.44). A parallel ResNet50 model, described in the report, reached 80.3% test accuracy and 0.790 macro F1. Its code is not part of this repository.

## Conclusions

* **Four out of five paintings are attributed correctly**, which is good enough to sort or tag a large collection, but not to authenticate a work.
* **How the model is trained matters more than what is added to it.** Fine tuning and averaged views beat attention and focal loss, which added little or nothing.
* **A small model is enough.** EfficientNetB0 with 5.3 million parameters matched ResNet50 with 25.6 million, which means lower running costs. The amount of data seems to be the real limit.
* **Accuracy varies by artist.** A business should let the model handle the clear cases and send artists with mixed styles to an expert.

The full write up is in `report/painting_classification_report.docx`.

## Tech stack

Python 3.10, TensorFlow and Keras 2.15, `scikit-learn`, OpenCV, Pillow, pandas, NumPy, Matplotlib, Seaborn

## How to run

1. Run `pip install -r requirements.txt`. A GPU is strongly recommended.
2. Arrange the images as `wikiart_split/train_ds/<artist>/`, `wikiart_split/val_ds/<artist>/` and `wikiart_split/test_ds/<artist>/`.
3. Run `wikiart_classification.ipynb` from top to bottom. Models and charts are written to `outputs/`.
