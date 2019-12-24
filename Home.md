# Welcome to the Machine Learning project for Sports Video Analysis!

The mission is to develop an open source machine learning solution which will use computer vision to analyse (home made) sports videos. 

For starters I want to focus on Basketball games but the solution should also be applicable to any sport which has players and a court. 

Further documentation, code examples and eventually a working open-source solution will get published on GitHub.

Feel free to contact me if you want to help out, have suggestions or know about existing open source projects that we can (re)use.

# Project Goals

Short (1 and 2) and long term (3 and 4) project goals.

1. Player tracking per team.
2. Video mapping onto 2D basketball court.
3. Game play action detection (with tagging) and analytics
4. More advanced game analytics like lay-up, dunk, pick & roll, running distance, etc.

Basically similar to the football analytics video shown below but then for basketball and open sourced.

<a href="https://www.youtube.com/watch?v=hs_v3dv6OUI" target="_blank"><img width="1908" alt="FootbalAnalysis" src="https://user-images.githubusercontent.com/179457/70863800-28c20180-1f4c-11ea-9774-fd1bcb79e464.png"></a>

# Machine Learning Models

Based on the [Player Tracking and Analysis of Basketball Plays](https://web.stanford.edu/class/ee368/Project_Spring_1415/Reports/Cheshire_Halasz_Perin.pdf) paper, the following machine learning models need to be created.

<img width="960" alt="Models" src="https://user-images.githubusercontent.com/179457/70849391-f34ee280-1e7d-11ea-8044-db5b78b07ba9.png">

1. Court Detection - find lines of the court ✅
2. Person Detection - detect individuals ✅
3. Player Detection - players detection standing on the court ✅
4. Player Team Colour Classification - classify players per team 🆘
5. Player Tracking - Keep positions information frame by frame 🆘
6. Mapping via Homography - translate onto a court ❎(almost)

## Court Detection

Explained in [Court Reconstruction for Camera Calibration in Broadcast Basketball Videos](https://people.cs.nctu.edu.tw/~yushuen/data/BasketballVideo15.pdf) [2]

> The video frames that we obtained from Youtube were initially converted from the BGR to the HSV (hue, saturation
and value) color model. We then focused on the H-plane in order to create a binary model of the system. Then, we
proceeded to perform erosion and dilation of the image in order to get rid of artifacts that were not related to the court. Subsequently, we made use of the Canny edge detector to detect the lines in our system. Finally, we performed the Hough transform in order to detect the straight lines in the system.

<img width="1302" alt="Court" src="https://user-images.githubusercontent.com/179457/70851421-323c6280-1e95-11ea-80b9-dde97f12cf1d.png">

As you can see in the court images below, these are not NBA courts.  Many criss cross lines define a basketball court which will make it very hard to auto detect.  

<img width="548" alt="Courts" src="https://user-images.githubusercontent.com/179457/71198821-f0e0f400-2294-11ea-8253-3d6ff20fcbf9.png">

Let's have a closer look at a few strategies.  

### Court Detection v1 

* Converting the image to HSV
* Isolating pixels within a given hue range
* Developing a bitwise-AND mask
* Using Canny edge detection
* Using Hough Transformation

<img width="548" alt="Masking" src="https://user-images.githubusercontent.com/179457/71198482-29cc9900-2294-11ea-927b-277d6298a972.png">

The Python code ["court_detection1.py"](https://github.com/stephanj/basketballVideoAnalysis/blob/master/court-detection/court_detection1.py) is included in this project.

Basketball court detection (with too many lines) will be very difficult to identify using above strategies.

### Court Detection using binary segmentation using auto encoders v2
An auto encoder for sports field segmentation will be required as explained in the [Classification of Actions](https://www.researchgate.net/publication/330534530_Classificazione_di_Azioni_Cestistiche_mediante_Tecniche_di_Deep_Learning)  by Simone Francia (see section 3.2.2 : Auto encoder model of the basketball court)

<img width="853" alt="court" src="https://user-images.githubusercontent.com/179457/71194460-3b11a780-228c-11ea-8463-4dc84c2b4e5a.png">

#### Field Segmentation Datasets

In order for training to work, a 100,000-frame dataset of basketball courts is required.
To do this, about 1000 frames needs to be extracted from each game which is then used for the creation of the data set. 
The size of the dataset can be increased through simple data augmentation techniques.

<img width="541" alt="CourtMarkers" src="https://user-images.githubusercontent.com/179457/71196279-07d11780-2290-11ea-87d7-63d342130ddd.png">

>Through the OpenCV function cv2.polylines it is possible to create n points {p1, p2, .., pn } on the image plane. These points are then used to draw a polygon. 

```python
def draw_poly_box(frame, pts, color=[0, 255, 0]):
    """Draw polylines bounding box.

    Parameters
    ----------
    frame : OpenCV Mat
        A given frame with an object
    pts : numpy array
        consists of bounding box information with size (n points, 2)
    color : list
        color of the bounding box, the default is green

    Returns
    -------
    new_frame : OpenCV Mat
        A frame with given bounding box.
    """
    new_frame = frame.copy()
    temp_pts = np.array(pts, np.int32)
    temp_pts = temp_pts.reshape((-1, 1, 2))
    cv2.polylines(new_frame, [temp_pts], True, color, thickness=2)

    return new_frame
```

This polygon, annotated by manually, is interpreted as a field (basketball court) and colored white inside, while the outside will be black.

<img width="555" alt="BlackWhiteCourt" src="https://user-images.githubusercontent.com/179457/71196872-a8bfd280-2290-11ea-97f5-f6fc4beedea6.png">

#### Data Augmentation for the Dataset Field

> The annotation of the field has been carried out for one frame every second, and being the videos of 25 fps, it is equivalent to annotating a frame every 25. The annotation of 1000 frames is not sufficient to create a robust auto-coder model; for this reason, some Data Augmentation solutions have been adopted in order to provide the autoencoder model with a sufficient number of examples for training.

Every court image can also be rotated with an angle ranging from -15 and 15. From each original court image two other combinations are created, choosing a random angle between the interval. 

<img width="566" alt="rotated" src="https://user-images.githubusercontent.com/179457/71199270-e3783980-2295-11ea-92f6-552c7277afea.png">

First result from (mini) basketball courts dataset using Mark R-CNN 

<img width="1430" alt="FirstOne" src="https://user-images.githubusercontent.com/179457/71411826-3746a200-264b-11ea-8a4f-4b0ba0a6cd15.png">

## Persons Detection

Object detection locates the presence of an object in an image and draws a bounding box around that object, in our case this would be a person.  

Common Object Detection model architectures are :

* R-Convolutional Neural Networks or R-CNN
* Fast R-CNN
* Faster R-CNN
* Mask R-CNN
* SSD (Single Shot MultiBox Defender)
* YOLO (You Only Look Once)
* Objects as Points
* Data Augmentation Strategies for Object Detection 

You can find a [working example by Arun Ponnusamy](https://github.com/arunponnusamy/object-detection-opencv) using [Yolo](https://pjreddie.com/darknet/yolo/) and [OpenCV](https://opencv.org/).  The result image is shown below.

![persons](https://user-images.githubusercontent.com/179457/70849159-02806100-1e7b-11ea-8c16-e68f8865e9ea.jpg)

Another approach is using Convolutional Neural Networks like TensorFlow.  More details on the different model architectures can be found in [A 2019 Guide to Object Detection](https://heartbeat.fritz.ai/a-2019-guide-to-object-detection-9509987954c3).

Mask R-CCN allows us to segment the foreground object from the background as shown in this [Mask R-CNN example](https://github.com/matterport/Mask_RCNN) and the image below.  This will help in the next model where we'll detect a player and based on color classification link them to a team. 

[<img width="2025" alt="defence" src="https://user-images.githubusercontent.com/179457/70865878-af81d900-1f62-11ea-85d1-44db19a0f7f3.jpg">](https://www.youtube.com/watch?v=yEqGTSd5DQU)

## Player Detection and Color Classification

<img width="969" alt="PlayerDetection" src="https://user-images.githubusercontent.com/179457/70851455-ac6ce700-1e95-11ea-9023-cac328f030e6.png">

Excerpt from [Learning to Track and Identify Players from Broadcast Sports Videos](https://www.cs.ubc.ca/~murphyk/Papers/weilwun-pami12.pdf) [4].

>In order to reduce the number of false positive detections, we use the fact that players of the same team wear
jerseys whose colors are different from the spectators, referees, and the other team. Specifically, we train a
logistic regression classifier [32] that maps image patches to team labels (Team A, Team B, and other), where image patches are represented by RGB color histograms. We can then filter out false positive detections (spectators and referees) and, at the same time, group detections into their respective teams. Notice that it is possible to add color features to the DPM detector and train a player detector for a specific team [33]. However, [33] requires a larger labeled training data, while the proposed method only needs a handful examples.
After performing this step, we significantly boost precision to 97% while retaining a recall level of 74%.

![classification](https://user-images.githubusercontent.com/179457/70867575-317bfd00-1f77-11ea-8eff-e02e7c49014f.png)

The [Mask R-CNN application](https://github.com/stephanj/basketballVideoAnalysis/tree/master/mask-rcnn) allows us to extract the segmented image of each identified person. Extracting the dominate colors per segmented image should allow us to classify the players by team.  However for some unknown reason the used python code to accomplish this doesn't identify the yellow jersey color (yet).

See also [Player Tracking and Analysis of Basketball Plays](https://web.stanford.edu/class/ee368/Project_Spring_1415/Reports/Cheshire_Halasz_Perin.pdf).

## Players Tracking

![download (5)](https://user-images.githubusercontent.com/179457/71120901-9afd4500-21dd-11ea-9013-380a94d27f70.png)

Excerpt from [Learning to Track and Identify Players from Broadcast Sports Videos](https://www.cs.ubc.ca/~murphyk/Papers/weilwun-pami12.pdf) [4].

> Face recognition is infeasible in this domain, because image resolution is too low even for human to identify
players. Recognising jersey numbers is possible, but still very challenging. We tried to use image thresholding to
detect candidate regions of numbers, and run an OCR to recognise them. However, we got very poor results because image thresholding cannot reliably detect numbers, and the off-the-shelf OCR is unable to recognise numbers on deformed jerseys. Frequent pose and orientation changes of players further complicate the
problem, because frontal views of faces or numbers are very rare from a single camera view. We adopt a different approach, ignoring face and number recognition, and instead focusing on identification of players as entities. We extract several visual features from the entire body of players. These features can be faces, numbers on the jersey, skin or hair colors. By combining all these weak features together into a novel Conditional Random Field (CRF), the system is able to automatically identify sports players, even in video frames taken from a single pan-tilt-zoom camera.

The open source [Alpha Pose project](https://github.com/MVIG-SJTU/AlphaPose) can detect a human body within an image and provide a full description of a human pose.

Alpha Pose is the “first real-time multi-person system to jointly detect human body, hand, and facial key points on single images using 130 key points.

<img width="1850" alt="BodyPose" src="https://user-images.githubusercontent.com/179457/70863757-c537d400-1f4b-11ea-9e29-9015f5b07560.png">

Once we can identify a body pose the direction can be calculated and these can be mapped onto a 2D playing plane/field/court as shown above.

## Court Mapping via Homography

How can we map a player in a video onto a 2D court?

A homography is a perspective transformation of a plane (in our case a basketball court) from one camera view into a different.  Basically with a perspective transformation you can map 3D points onto 2D image using a transformation matrix.

<img width="1135" alt="Mapping" src="https://user-images.githubusercontent.com/179457/70849554-488bf380-1e80-11ea-96ce-acbbd0dd2e50.png">

> By having the dimensions of the court, we are able to find a 3x3 homography matrix that is computed using an affine transform. Each player’s position is then multiplied by the homography matrix that projects them into the model court.

See also this scientific paper on [A Two-point Method for PTZ Camera Calibration in Sports](https://www.groundai.com/project/a-two-point-method-for-ptz-camera-calibration-in-sports/1) [22]

![A Two-point Method for PTZ Camera Calibration in Sports](https://user-images.githubusercontent.com/179457/70851334-1edcc780-1e94-11ea-8ede-1ec30cb5d861.jpg)

A [Python demo](https://github.com/stephanj/basketballVideoAnalysis/blob/master/homography-mapping/demo.py) on how to use the OpenCV Homography algorithm can be seen below.  

```python
import cv2
import numpy as np

# Read source image.
img_src = cv2.imread('images/3DCourtBasketball.jpg')
cv2.imshow("3D", img_src)
cv2.waitKey(0)

# Four corners of the 3D court in source image (start top-left corner and go anti-clock wise)
pts_src = np.array([[125, 128], [70, 350], [622, 163],[391, 112]])

# Read destination image.
img_dst = cv2.imread('images/2DCourtBasketball.jpg')
cv2.imshow("2D", img_src)
cv2.waitKey(0)

# Four corners of the court in destination image (start top-left corner and go anti-clock wise)
pts_dst = np.array([[8, 7],[8, 355],[631, 355],[631, 7]])

# Calculate Homography
h, status = cv2.findHomography(pts_src, pts_dst)
  
# Warp source image to destination based on homography
img_out = cv2.warpPerspective(img_src, h, (img_dst.shape[1], img_dst.shape[0]))
cv2.imshow("Warped", img_out)
cv2.waitKey(0)
```

Source image of the basketball court taken from video:

![3DCourtBasketball](https://user-images.githubusercontent.com/179457/71248810-18c76a80-231c-11ea-8d4b-bdbe0bf3f785.jpg)

Destination image of a basketball court:

![2DCourtBasketball](https://user-images.githubusercontent.com/179457/71248804-1533e380-231c-11ea-94cf-13efb6d20a8f.jpg)

Warped source image to destination image based on homography

![result](https://user-images.githubusercontent.com/179457/71248814-1b29c480-231c-11ea-8c94-8c022dfd4d9c.png)

## More Advanced Machine Learning Models

In a future version of the project we could also consider adding Start of Game (SoC), Track Ball and Goal (score) machine learning models. 

### Start of Game (SoG) 

If we want to solution to automatically analyse a video we could also considering adding a Start of Game (SoC) model.  This identifies the players at a certain position on the court which will flag the beginning of a game or quarter when doing basketball analysis. 

### Track Ball

Tracking the ball will be a requirement when we want to achieve scoring analytics.  Some very interesting research studies have been published on this subject : [A deep learning ball tracking system in soccer videos](https://www.sciencedirect.com/science/article/pii/S123034021830146X) [5]

An example of tracking a large ball using OpenCV can be found [here](https://www.pyimagesearch.com/2015/09/14/ball-tracking-with-opencv/).

### Pose estimator

<img width="762" alt="Shot" src="https://user-images.githubusercontent.com/179457/70861945-90208700-1f35-11ea-8b2b-8fd29b9bc912.png">

> Alpha Pose is the “first real-time multi-person system to jointly detect human body, hand, and facial key points (in total 130 key points) on single images,”. The solution is capable of taking in an image and detecting key points (eyes, nose, various joints, etc.) on all human figures in the image. This allows the full description of a human pose in an image.

[Alpha Pose](https://www.mvig.org/research/alphapose.html) can potentially be a building block to detect shots, layups, dunks etc.

![posetrack](https://user-images.githubusercontent.com/179457/70861877-7e8aaf80-1f34-11ea-9049-a48fb16f8135.gif)

A must read related document is [Sports Analytics With Computer Vision](http://openworks.wooster.edu/cgi/viewcontent.cgi?article=10456&context=independentstudy) [7].
And another great article giving an overview on the available [human pose estimation solutions](https://heartbeat.fritz.ai/a-2019-guide-to-human-pose-estimation-c10b79b64b73).

![download (1)](https://user-images.githubusercontent.com/179457/71117004-8ae16780-21d5-11ea-9560-2fa224b30ab2.png)

### Shot Detection

Another very interesting machine learning model that we can use is the open source project on [basketball shot detection and analysis](https://github.com/browlm13/Basketball-Shot-Detection) shared by [Rembert Daems](https://www.linkedin.com/in/rembert-daems/) (Thanks for the info).  

> This program is able to detect when a shot occurs and fill in the balls flight from captured data. It calculates the balls initial velocity and launch angle. It is able to estimate the balls flight perpendicular to the camera plane (The z axis) using a single camera. The program is also able to detect when the balls flight is interrupted by another object and will drop those data points.

![shot_2](https://user-images.githubusercontent.com/179457/70861665-990f5980-1f31-11ea-866e-5d14fa02db0b.gif)

### Actions recognition

[Simone Francia](https://www.linkedin.com/in/simone-francia-365aa910a/) developed a [basketball action recognition dataset](https://github.com/simonefrancia/SpaceJam) as shown in the video below.   

The dataset uses [Numerical Binary Python files](https://towardsdatascience.com/why-you-should-start-using-npy-file-more-often-df2a13cc0161) (.NPY) but for the moment I have no idea how to use them, suggestions are welcome.
I've contacted Simone to get more details but no response yet.

[<img width="2025" alt="defence" src="https://user-images.githubusercontent.com/179457/70864235-8eb08800-1f50-11ea-9ddc-7195557748bb.png">](https://www.youtube.com/watch?v=PEziTgHx4cA)

### Goal (Score)

Eventually we also want to have a model which can identify when a player makes a goal (in basketball this can be a free throw which is one point, two or three points).   As confirmed by the ML6 presentation, different Goal modals will need to be combined.  For example audio peaks could be an indication that a goal was made, of course ball tracking towards to hoop and "entering" the "ring" are all events which could identify a goal. 

Another idea (when possible) is to do OCR of the score board and see when the score increases as a confirmation of a goal.  Of course the majority of the home made videos do not include the score board.

Further research is required and suggestions are always welcome.

# Ensemble Learning

Once we have the different models working we'll most likely need to "stack" them.  Basically using the output from one model as the input for another one.  Or combine similar models to obtain a better predictive performance.

See also [A Comprehensive Guide to Ensemble Learning (with Python codes)](https://www.analyticsvidhya.com/blog/2018/06/comprehensive-guide-for-ensemble-models/)

One technique of ensemble learning is stacking.

> Stacking is a way to ensemble multiple classifications. The point of stacking is to explore a space of different models for the same problem. The idea is that you can attack a learning problem with different types of models which are capable to learn some part of the problem, but not the whole space of the problem. So, you can build multiple different learners and you use them to build an intermediate prediction, one prediction for each learned model. Then you add a new model which learns from the intermediate predictions the same target.

> This final model is said to be stacked on the top of the others, hence the name. Thus, you might improve your overall performance, and often you end up with a model which is better than any individual intermediate model. 

![stacking](https://user-images.githubusercontent.com/179457/70852196-09b96600-1e9f-11ea-8f7a-d289dc7ec9e5.png)

https://www.geeksforgeeks.org/stacking-in-machine-learning/

# Training Data

Over the past 7 years I've recorded my son's basketball games and these are available on [YouTube](https://www.youtube.com/channel/UCXKvUa3P3C_FmboKzNSs3cg/videos).  We have thousands of hours of training data which we can use to test and train our machine learning models!

<img width="1310" alt="YouTubeData" src="https://user-images.githubusercontent.com/179457/70849594-e8498180-1e80-11ea-9450-b59bfcc9fc9b.png">

# "AI" Hardware (on a budget)

![Jetson-Nano_3QTR-Front_Left_trimmed](https://user-images.githubusercontent.com/179457/71237275-6387b900-2301-11ea-93d7-157b5ac136d9.jpg)

This [NVIDIA Jetson Nano board](https://developer.nvidia.com/embedded/jetson-nano-developer-kit) could be an interesting and in-expensive solution to train and deploy the Sports Analytics machine learning software.

According to NVIDIA this is a small, powerful computer that let us run multiple neural networks in parallel for applications like "image classification, object detection, segmentation, and speech processing." 

# Architecture

Once it comes to the architecture we're back on solid ground and have enough experience to make something beautiful.

The machine learning models can get integrated using an architecture explained by [ML6](https://ml6.eu/) at [Devoxx Belgium 2019](https://www.youtube.com/watch?v=171cDTeK3D0) [3].

<img width="768" alt="GoogleArchitecture" src="https://user-images.githubusercontent.com/179457/70849711-87bb4400-1e82-11ea-8c75-a94f2fee1446.png">

As you can see the architecture is based on Google Cloud but I'm convinced this architecture can most likely also be accomplished using Amazon, IBM or even Microsoft cloud services.

## Data crunching

As explained in [3] some models will only need one video frame others will need multiple frames sorted by a  timestamp (time-series) to analyse for example player movement.  

A possible approach could be accomplished as follows:

<img width="807" alt="datacrunching" src="https://user-images.githubusercontent.com/179457/70849976-a3741980-1e85-11ea-8cf3-ce58567f6180.png">

# Start recording games?

* Make sure to read [How to record a Basketball game (on a budget)?](https://www.linkedin.com/pulse/how-record-basketball-game-budget-stephan-janssen)

# Commercial solutions

* [Second Spectrum](https://www.secondspectrum.com/index.html). See also this non technical [TED talk by Rajiv Mageswaran](https://www.ted.com/talks/rajiv_maheswaran_the_math_behind_basketball_s_wildest_moves).  
* [PlaySight](https://playsight.com/) has an AI solution to analyse sport games.
* Any others?

# ML Sporting references

* [Player Tracking and Analysis of Basketball Plays](https://web.stanford.edu/class/ee368/Project_Spring_1415/Reports/Cheshire_Halasz_Perin.pdf) [1]
* [Court Reconstruction for Camera Calibration in Broadcast Basketball Videos](https://people.cs.nctu.edu.tw/~yushuen/data/BasketballVideo15.pdf) [2]
* [Video Analytics for Football games by Sven Degroote at Devoxx Belgium 2019](https://www.youtube.com/watch?v=171cDTeK3D0) [3]
* [Learning to Track and Identify Players from Broadcast Sports Videos](https://www.cs.ubc.ca/~murphyk/Papers/weilwun-pami12.pdf) [4]
* [A deep learning ball tracking system in soccer videos](https://www.sciencedirect.com/science/article/pii/S123034021830146X) [5]
* [Shot Detection project on GitHub](https://github.com/browlm13/Basketball-Shot-Detection) [6]
* [Sports Analytics With Computer Vision](http://openworks.wooster.edu/cgi/viewcontent.cgi?article=10456&context=independentstudy) [7]
* [An accurate multi-person pose estimator](https://github.com/MVIG-SJTU/AlphaPose) [8]

# Mask R-CNN 
* [Mask R-CNN with OpenCV example](https://www.pyimagesearch.com/2018/11/19/mask-r-cnn-with-opencv/)

# Pose Machines
* [Detection Free Human Instance Segmentation using Pose2Seg and PyTorch](https://towardsdatascience.com/detection-free-human-instance-segmentation-using-pose2seg-and-pytorch-72f48dc4d23e
)
* [Pose2Seg project](https://github.com/erezposner/Pose2Seg)
* [A 2019 Guide to Human Pose Estimation](https://heartbeat.fritz.ai/a-2019-guide-to-human-pose-estimation-c10b79b64b73)
* [HAMR — 3D Hand Shape and Pose Estimation from a Single RGB Image](https://heartbeat.fritz.ai/hamr-3d-hand-shape-and-pose-estimation-from-a-single-rgb-image-225cba26ce2)

# Homography References
* [Object tracking using Homography – OpenCV 3.4 with python 3](https://pysource.com/2018/06/05/object-tracking-using-homography-opencv-3-4-with-python-3-tutorial-34/) [20]
* [Mapping Camera Coordinates to a 2D Floor Plan](https://zbigatron.com/mapping-camera-coordinates-to-a-2d-floor-plan/) [21]
* [A Two-point Method for PTZ Camera Calibration in Sports](https://www.groundai.com/project/a-two-point-method-for-ptz-camera-calibration-in-sports/1) [22]

