import cv2
import numpy as np
from scipy.signal import wiener

# input is not th eraw footage but a cleaned version run through ffmpeg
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


#percentage timer set up
total_frames = int(rawFootage.get(cv2.CAP_PROP_FRAME_COUNT))
frame_count = 0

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

    # --- process Y channel to Y_cleaned --------------------------------------------------------

    # smooth and remove noise, median + weiner
    Y_median = cv2.medianBlur(Y, 5)
    Y_float = Y_median.astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):  # ignore divide by zero warnings, will fix later
        Y_weiner = wiener(Y_float, mysize=(5, 5)) # mysize is neigboorhood window, 5->smoother, 3->details
    Y_weiner = np.nan_to_num(Y_weiner, nan=0.0) # divide by zero protection
    Y_weiner = np.clip(Y_weiner, 0, 255).astype(np.uint8) # brightness cap + back to 8 bit

    # increase resolition, maybe bilinear or bicubic

    # edge preservation, unsharp or laplacian

    # merge split arrays back together and revert to BGR color model
    merged = cv2.merge([Y_weiner, Cr, Cb])
    processed_frame = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    # ------------------------------------------------------------------------------------------

    processed_frame = frame

    # put restored frame back in video
    out.write(processed_frame)
    frame_count += 1

    # update percentage timer
    if frame_count % 100 == 0:
        percent = (frame_count / total_frames) * 100
        print(f"Progress: {frame_count}/{total_frames} frames ({percent:.1f}%)")

# release the files to close write privillage
rawFootage.release()
out.release()
print("Video saved successfully.")