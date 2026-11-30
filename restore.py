import cv2
import numpy as np

# open input video
rawFootage = cv2.VideoCapture("clean_drone1.mp4")

if not rawFootage.isOpened():
    raise IOError("Error: input vid won't open.")

# get input video properties to create correct output video
fps = rawFootage.get(cv2.CAP_PROP_FPS)
width = int(rawFootage.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(rawFootage.get(cv2.CAP_PROP_FRAME_HEIGHT))

# create output video writer
fourCC = cv2.VideoWriter_fourcc(*"mp4v")  # 4 char code for .mp4 files
out = cv2.VideoWriter("drone_output.mp4", fourCC, fps, (width, height))

# loop through the video by frame
while True:
    read, frame = rawFootage.read()  # ret = True if a frame was read, False at end of video
    # frame is a 3D NumPy array in BGR order
    if not read:
        break # no error catching procedure if a frame doesn't read, fix later?

    # --- process frame ------------------------------------------------------------------------

    # convert BGR to YCrCb color model
    ycrcb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

    # split into the three choloe hcanels into seperate arrays
    Y, Cr, Cb = cv2.split(ycrcb_frame)

    # process Y channel to yCleaned
    yCleaned = cv2.medianBlur(Y, 3)

    # merge split arrays back together and revert to BGR color model
    merged = cv2.merge([yCleaned, Cr, Cb])
    processed_frame = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    # ------------------------------------------------------------------------------------------

    processed_frame = frame

    # put restored frame back in video
    out.write(processed_frame)

# release the files to close write privillage
rawFootage.release()
out.release()
print("Video saved successfully.")