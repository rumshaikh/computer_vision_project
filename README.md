# Seeing humans through blur: human silhouette identification in drone-style forest-fire images

Computer vision course project, Johannes Kepler University Linz (JKU), [semester/year].
Group project. I trained and evaluated the model described here.

## Task
Given blurred, monochrome images that resemble drone footage of a forest fire,
produce output images in which the human silhouette is clearly identified.

## Data
- About 200 monochrome images that resemble drone shots of a forest fire.
- The images were produced with the Airborne Optical Sectioning (AOS) light-field
  renderer (see "Acknowledgements").
- [How the images were split into training and test sets, e.g. 80/20.]

## Model
- [Model type and architecture.]
- [Framework, e.g. Python and PyTorch.]
- [Key training settings: epochs, image size, loss.]

## Evaluation
- [How the output was evaluated, e.g. metric used or visual inspection.]
- [Main result, with one number or one example image if you have it.]

## My contribution
- Trained the model.
- Evaluated the model.
- [Anything else you did.]

## How to run
1. [Install steps, e.g. Python version and `pip install -r requirements.txt`.]
2. [Training command.]
3. [Evaluation or inference command.]

## Repository contents
- `LFR/`: the AOS light-field renderer (C++/OpenGL). See `LFR/README.md`.
- [Notebook or script names]: [what each does.]

## Acknowledgements
The image-generation part builds on the AOS/LFR light-field renderer for
Airborne Optical Sectioning. It is not my work. [Link to the original repository
and authors.] Its original README is kept in `LFR/`.