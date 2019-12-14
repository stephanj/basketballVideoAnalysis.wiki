# Welcome to the Machine Learning project for Sports Video Analysis!

This open source project aims to analyse home made sports videos. 

For starters we'll focus on Basketball games but the techniques used should be applicable to any sport which has team players and a court. 

Out of scope (for now) is scoring by a player as this is a bit more complicated to achieve.

We'll use Python as the main language but eventually a Java version with [DeepLearning4J](https://deeplearning4j.org/) would also be an interesting project.

# Machine Learning Models

Based on [Player Tracking and Analysis of Basketball Plays](https://web.stanford.edu/class/ee368/Project_Spring_1415/Reports/Cheshire_Halasz_Perin.pdf) the following machine learning models need to be created.

<img width="960" alt="Models" src="https://user-images.githubusercontent.com/179457/70849391-f34ee280-1e7d-11ea-8044-db5b78b07ba9.png">

1) Court Detection - find lines of the court;
2) Person Detection - detect individuals;
3) Player Detection and Color Classification - players detection standing on the court and separate these individuals into two teams;
4) Player Tracking - Keep positions information frame by frame;
5) Mapping via Homography - translate onto a court


## Court Detection 

> The video frames that we obtained from Youtube were
initially converted from the BGR to the HSV (hue, saturation
and value) color model. We then focused on the H-plane
in order to create a binary model of the system. Then, we
proceeded to perform erosion and dilation of the image in
order to get rid of artifacts that were not related to the court.
Subsequently, we made use of the Canny edge detector to
detect the lines in our system. Finally, we performed the
Hough transform in order to detect the straight lines in the
system.

## Persons Detection

![persons](https://user-images.githubusercontent.com/179457/70849159-02806100-1e7b-11ea-8c16-e68f8865e9ea.jpg)

Identifying persons in an image is relatively easy with [YoloV3](https://pjreddie.com/darknet/yolo/) and [OpenCV](https://opencv.org/).
The above image was accomplished based on an example developed by [Arun Ponnusamy](https://github.com/arunponnusamy/object-detection-opencv) using Yolo and OpenCV.

## Player Detection and Color Classification

## Players Tracking 

## Court Mapping via Homography


# ML Sporting references

* [Player Tracking and Analysis of Basketball Plays](https://web.stanford.edu/class/ee368/Project_Spring_1415/Reports/Cheshire_Halasz_Perin.pdf) [1]
* [Court Reconstruction for Camera Calibration in Broadcast Basketball Videos](https://people.cs.nctu.edu.tw/~yushuen/data/BasketballVideo15.pdf) [2]
* [Video Analytics for Football games by Sven Degroote at Devoxx Belgium 2019](https://www.youtube.com/watch?v=171cDTeK3D0) [3]
* [Learning to Track and Identify Players
from Broadcast Sports Videos](https://www.cs.ubc.ca/~murphyk/Papers/weilwun-pami12.pdf) [4]

# Homography References
* [Object tracking using Homography – OpenCV 3.4 with python 3](https://pysource.com/2018/06/05/object-tracking-using-homography-opencv-3-4-with-python-3-tutorial-34/) [5]
* [Mapping Camera Coordinates to a 2D Floor Plan](https://zbigatron.com/mapping-camera-coordinates-to-a-2d-floor-plan/) [6]

