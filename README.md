# Tech Arena 2025

The goal of this challenge is to extract anthropometric data of the human head and ears from a series of RGBD images of a human subject. Anthropometric data refers to measurements of the human anatomy, in this case the human head and ears. The images of the human head from which the anthropometric measurements should be extracted are taken from various angles around the subject and include both RGB data as well as depth information. Here is an overview of the process (just for illustration, images of an artificial instead of a real human head are displayed): 

![system_overview](img/system_overview.png)

The submitted models are expected to accept a fixed number of subject images taken from predefined camera positions and to output specific anthropometric measurements of the human head and pinnas.

For model training, a dataset of subject images and corresponding anthropometric measurements is provided. The subject images are taken from horizontal camera positions around the subject at a 5 degree resolution (72 images per subject). These RGBD images are provided in [HEIC format](https://en.wikipedia.org/wiki/High_Efficiency_Image_File_Format). The anthropometric data contains 1 measurement of the head and 5 measurement of each pinna (left and right), resulting in an 11-dimensional vector. Details about the anthropometric features can be found [below](#anthropometrics).


The model should be able to work with 3 different sets of input images:
1. images from all directions (72 images)
2. front images only (36 images)
3. only front, left and right images (3 images)

The order of the images, i.e. their camera positions relative to the subject, will remain fixed.

# Preparation

## Dataset

The default data source for this challenge is the [SONICOM](https://www.sonicom.eu/) dataset. While the anthropometric measurements for all subjects are provided as part of this project, the subject images need to be obtained from SONICOM.

**To obtain access to the images, a *data sharing permission form* needs to be signed by all team members. The form can be obtained by navigating to the *submission section* of your team. Please download the form, fill in the names of *all* team members as well as their signatures, and upload the signed document on the same page. Please also provide a single email address of one of the team members to which the download information will be sent.**

**After submission of the signed form, you will receive an email giving you access to the SONICOM images. We try to keep the time between submission and access as short as possible, but since there is manual work involved, it might take several days before you can access the data.**

Once your team has access, open the download platform and download all image folders (`P0001`, `P0002`, ..., `P0317`). Should the downloaded `.zip` file be corrupt, download the folders in smaller batches.

(Disclaimer: the images are actually mirror images of the subjects, due to the way the pictures were taken. The provided antropometrics account for this, so left and right pinna anthropometrics correspond to the left and right ears as seen in the images. Should you consider using the SONICOM mesh data, be aware that those are flipped w.r.t. the images.)


## Code

Set up your python environment and install all required packages.
```bash
pip install -r requirements.txt
```

If you intend to access the image metadata using [`PyExifTool`](https://pypi.org/project/PyExifTool/), the [`exiftool` command-line tool](https://exiftool.org/) needs to be installed and made available on the `PATH`.

For details on how to use the provided code resources, see the [Jupyter notebook](getting_started.ipynb).


# Evaluation

The submitted systems will be evaluated on an undisclosed set of subjects. For each subject, all sets of input images (full circle, front only and front/left/right) will be used as input to the model. The outputs will be compared against the ground truth anthropometric measurements.

To compare the model output to the ground truth anthropometric measurements, the Euclidean distance between the standardized feature vectors is computed. For an $N$-dimensional feature vector $\mathbf{x} = [x_1, x_2, \ldots, x_N]^T$, standardization is achieved independently for each feature dimension $x_i$ by subtracting its mean $\mu_i$ and dividing by its standard deviation $\sigma_i$:
$$ s_i = \frac{x_i - \mu_i}{\sigma_i}, $$
resulting in a standardized feature vector $s = [s_1, s_2, \ldots, s_N]^T$. The Euclidean distance between the standardized output $s_{\text{out}}$ and the standardized ground truth $s_{\text{gt}}$ is then computed as:
$$ d(s_{\text{out}}, s_{\text{gt}}) = \sqrt{\sum_{i=1}^N (s_{\text{out}, i} - s_{\text{gt}, i})^2 } $$
This metric is implemented in the [`metrics.py`](src/metrics.py) module.

The overall score will be computed as the mean across all subjects and input image sets. Since the applied metric is a distance, it means that a lower score corresponds to a better result. 


# Submission

Systems need to be submitted through the challenge platform, and can be updated at any time before the end of the challenge. Only the latest submission will be considered for each team and will be displayed on the leaderboard of the challenge.

Each submitted model needs to implement the `Extractor` class in the [`extractor.py`](src/extractor.py) module. This class will be used for automatic evaluation on a hidden test data set, and the score will be reported on the leaderboard.

The final submission at the end of the challenge must include:
1. the source code to extract anthropometric parameters from RGBD images
2. a brief documentation of the algorithm
3. for AI-based solutions: the training code as well as a reference to any additional datasets used


# Background

*Binaural audio rendering* is the process of simulating sound sources in 3D space around a listener. It is not only used for virtual reality and augmented reality applications, but has made its way into mobile devices to provide immersive user experiences when listening to audio content (music, movies, radio play, etc.). 

In order to provide the illusion of sounds coming from various directions, sound source signals are convolved with so-called *head-related transfer functions (HRTFs)*. Those HRTFs encode the relevant binaural cues that let the listener perceive the sound from a certain direction.

However, HRTFs are influenced by the human anatomy. The pinna for example causes direction-dependent sound reflections and the head causes frequency-dependent sound attenuation due to shadowing effects. Therefore, HRTFs of individuals differ due to anatomic differences. Listening to rendered audio content using HRTFs of a different individual can have a detrimental effect on the perceived sound quality, and can lead to inaccurate localization and an undesired sound color. Hence there is a demand for obtaining *individual HRTFs* to provide personalized audio rendering.

Obtaining accurate individual HRTFs usually requires time-consuming acoustic measurements and does not scale to a large user group. A cost-effective alternative would be to simulate these HRTFs based on anthropometric measurements extracted from user-provided images or videos. 

The goal of this challenge is therefore to obtain these anthropometric measurements from a set of RGBD images.

# Anthropometrics

The provided anthropometrics are based on a number of landmark points on the subject's head and pinna. Each dimension in the anthropometric feature vector represents the Euclidean distance between two landmark points.
The landmark points for each pinna are defined as follows:

<img src="img/landmarks.png" alt="pinna landmarks" width="600"/>

| Landmark | Description |
| -------- | ----------- |
| A | point on the ridge of the tragus at the height of the ear canal entrance |
| B | lowest point of the intertragal notch |
| C | midpoint on the upper ridge of the antihelix |
| D | point on the ridge of the antihelix at the same height as the ear canal entrance |
| E | point on the outer ridge of the helix at the same height as the ear canal entrance |
| F | top point of the inner ridge of the helix |
| G | top point of the outer ridge of the helix |
| H | lowest point of the ear lobe |
| I | point at right ear canal entrance |
| J | point at left ear canal entrance |

The anthropometrics are then defined as:

<img src="img/anthropometrics.png" alt="pinna anthropometrics" width=600/>

$x_1 = |\overline{IJ}|, p_{1} = |\overline{BC}|, p_2 = |\overline{AD}|, p_3 = |\overline{CF}|, p_4 = |\overline{GH}|, p_5 = |\overline{AE}|$

<!-- $$
\begin{align*}
x_1 &= |\overline{IJ}|\\
d_{(1+2)} &= |\overline{BC}|\\
d_3 &= |\overline{AD}|\\
d_4 &= |\overline{CF}|\\
d_5 &= |\overline{GH}|\\
d_6 &= |\overline{AE}|
\end{align*}
$$ -->



The overall anthropometrics feature vector is formed as: 

$\mathbf{a} = [x_1, p_{1, \text{left}}, \ldots, p_{5, \text{left}}, p_{1, \text{right}}, \ldots, p_{5, \text{right}}]^T$