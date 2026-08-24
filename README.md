# Model Confidence vs Human Judgement on CIFAR-10

## The question

A multilayer perceptron trained on CIFAR-10 reaches 58.95% test accuracy. People
reach roughly 95%. That gap is not interesting on its own.

The interesting question is a different one. **Are the two hard on the same
images?** If a network and a person stumble in the same places, the network has
picked up something about what makes an image genuinely ambiguous. If they
stumble in unrelated places, it has only learned its own private difficulty.

[CIFAR-10H](https://github.com/jcpeterson/cifar-10h) supplies the other half of the
comparison: the same 10,000 test images labelled by people, over 500,000 raw
annotations, about 51 per image, and a reaction time recorded for every one.

## The graph

![Model confidence against human reaction time](figures/part4_rt_correlation_final.png)

One point per test image. Horizontal is the probability the model assigned to the
correct label. Vertical is the mean time people took to answer it.

## What came out

Spearman correlation of **-0.3019** (p = 8.4e-210) between human reaction time and
model confidence. The sign is the expected one: the longer people took, the less
confident the model was.

The size is the honest part. A correlation of -0.30 accounts for under 10% of the
variance, and the plot shows it: a wide horizontal cloud centred around 1500 to
2000 ms across the entire confidence range, narrowing only slightly on the right.

The effect is much clearer at the extreme. On the hardest 5% of images for people
(mean reaction time at or above 2679.6 ms) the model's average confidence in the
correct label drops to **0.2932**, against **0.4779** over the whole test set. That
is a fall of about 38% on exactly the images people laboured over.

So difficulty is partly shared and only partly. Human reaction time is a
multi-factor measurement. It carries image complexity, visual distraction and motor
variation, none of which the model has any access to.

### The 79 images where people disagree with the label

Taking the human consensus as `argmax` over the annotation counts, there are
exactly 79 test images where the crowd disagrees with the official CIFAR-10 label.
Running the model on those:

| the model agrees with | share |
|---|---|
| the ground-truth label | 32.91% (26 of 79) |
| the human consensus | 35.44% (28 of 79) |

The model leans towards the people rather than towards the label, which is the
direction the ambiguity argument predicts. It leans by two images out of 79. That
is far too small to carry a conclusion, and it should not be reported as one.

## The model

Two architectures, both trained from scratch on CIFAR-10 with a fixed 45k/5k split
and `seed=42` throughout.

- **VanillaMLP**: a plain fully-connected baseline. It overfits badly, reaching
  about 79% train accuracy against 52% validation, a 27-point gap. That gap is what
  motivates the second architecture.
- **ImprovedMLP**: batch norm, dropout and augmentation, tuned by a 15-trial random
  search followed by a structured sweep. Winning configuration is layers
  `[1024, 512, 256]`, dropout 0.2, batch norm on, `lr=5e-4`, batch size 128,
  `weight_decay=1e-4`. Final test accuracy **58.95%**.

An MLP is the wrong tool for images, which is the point of the exercise. All the
human comparison runs on the ImprovedMLP.

## Also in figures/

Exploratory analysis of the dataset before any model was trained: per-class pixel
intensity deviation, a spatial variance heatmap, and an L2 similarity matrix over
class centroids. Learning curves for both architectures. The scatter of model
probability against human probability for the true label.

## Layout

```
cifar10h_experiment.py    the whole pipeline, in the four parts below
figures/                  figures
```

The script is one file, in the order it was written and run:

| lines | part |
|---|---|
| 24 to 99 | exploratory analysis |
| 100 to 199 | dataset statistics, transforms, loaders |
| 200 to 441 | VanillaMLP, training loop, early stopping, learning rate search |
| 442 to 618 | ImprovedMLP, random search, structured sweep |
| 619 to 733 | CIFAR-10H: the 79 conflict images, and model vs human probability |
| 734 to 829 | reaction time analysis |

## Running it

```bash
pip install -r requirements.txt
```

CIFAR-10 downloads itself. The human annotations do not, and three files from
[CIFAR-10H](https://github.com/jcpeterson/cifar-10h) need to sit in the working
directory: `cifar10h-counts.npy`, `cifar10h-probs.npy` and `cifar10h-raw.csv`.

```bash
python cifar10h_experiment.py
```

## License

MIT
