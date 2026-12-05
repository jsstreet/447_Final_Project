import cv2
import numpy as np
from collections import deque

#decov method
def wiener_deconv(img, sigma, K):
    h, w = img.shape
    ksize = 7
    psf_1d = cv2.getGaussianKernel(ksize, sigma) # bell curve weignts
    psf = psf_1d @ psf_1d.T # matrix multiply to get degredaation funtion

    psf_padded = np.zeros((h, w), dtype=np.float64)
    psf_padded[:ksize, :ksize] = psf
    psf_padded = np.roll(psf_padded, (-ksize // 2, -ksize // 2), axis=(0, 1)) # center 0,0 to prevent shifting

    # formula var from slides for frequency domain
    G = np.fft.fft2(img.astype(np.float64))
    H = np.fft.fft2(psf_padded)
    H_conj = np.conj(H)
    F_hat = (H_conj / (np.abs(H)**2 + K)) * G

    restored = np.real(np.fft.ifft2(F_hat)) # out of frequency domain back to spatial domain
    return np.clip(restored, 0, 255).astype(np.uint8)

# input is not th eraw footage but a cleaned version run through ffmpeg
# open input video
rawFootage = cv2.VideoCapture("test_clip.mp4")

if not rawFootage.isOpened():
    raise IOError("Error: input vid won't open.")

# get input video properties to create correct output video
fps = rawFootage.get(cv2.CAP_PROP_FPS)
width = int(rawFootage.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(rawFootage.get(cv2.CAP_PROP_FRAME_HEIGHT))
scale = 2
new_width = width * scale
new_height = height * scale

# create output video writer
fourCC = cv2.VideoWriter_fourcc(*"mp4v")  # 4 char code for .mp4 files
out = cv2.VideoWriter("drone_output.mp4", fourCC, fps, (new_width*2, new_height))


#percentage timer set up
total_frames = int(rawFootage.get(cv2.CAP_PROP_FRAME_COUNT))
frame_count = 0
# temp avg buffersfor each matrix
Y_buffer = deque(maxlen=5)
Cr_buffer = deque(maxlen=5)
Cb_buffer = deque(maxlen=5)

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

    # temporal avg, 3 frames
    Y_buffer.append(Y)
    Cr_buffer.append(Cr)
    Cb_buffer.append(Cb)
    if len(Y_buffer) < 5:
        continue
    Y_temp = np.median(Y_buffer, axis=0).astype(np.uint8)
    Cr_temp = np.median(Cr_buffer, axis=0).astype(np.uint8)
    Cb_temp = np.median(Cb_buffer, axis=0).astype(np.uint8)

    # smooth and remove noise, median + weiner
    Y_median_temporal = cv2.medianBlur(Y_temp, 3) # us temporal avg
    Y_median_spatial = cv2.medianBlur(Y_buffer[2], 3) # do not use temporal avg
    Cr_median_temporal = cv2.medianBlur(Cr_temp, 9)
    Cr_median_spatial = cv2.medianBlur(Cr_buffer[2], 9)
    Cb_median_temporal = cv2.medianBlur(Cb_temp, 9)
    Cb_median_spatial = cv2.medianBlur(Cb_buffer[2], 9)
    motion_mask = cv2.absdiff(cv2.absdiff(cv2.GaussianBlur(Y_buffer[2], (5, 5), 0), cv2.GaussianBlur(Y_temp, (5, 5), 0))) > 20 # if else bar to segment motion pixels from static pixels
    Y_median = np.where(motion_mask, Y_median_spatial, Y_median_temporal)
    Cr_median = np.where(motion_mask, Cr_median_spatial, Cr_median_temporal)
    Cb_median = np.where(motion_mask, Cb_median_spatial, Cb_median_temporal)
    Y_float = Y_median.astype(np.float64)
    
    Y_wiener = wiener_deconv(Y_float, sigma=1.0, K=0.15) # deconvolution

    Cr_blur = cv2.GaussianBlur(Cr_median, (9, 9), 0)
    Cb_blur = cv2.GaussianBlur(Cb_median, (9, 9), 0)


    # increase resolition, maybe bilinear or bicubic
    Y_upScale = cv2.resize(Y_wiener, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    Cr_upScale = cv2.resize(Cr_blur, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    Cb_upScale = cv2.resize(Cb_blur, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

    # edge preservation, unsharp or laplacian
    Y_for_lap = cv2.GaussianBlur(Y_upScale, (0, 0), sigmaX=1.2) #heavy blur to reduce lap noise
    lap = cv2.Laplacian(Y_for_lap, cv2.CV_64F, ksize=3)
    Y_sharp = Y_upScale.astype(np.float64) - (1.5 * lap) # incease laplacian intensity ,1x not strng enough
    Y_final = np.clip(Y_sharp, 0, 255).astype(np.uint8)

    # improve stauration in color layers
    Cr_boost = np.clip(128 + (Cr_upScale.astype(np.float32) - 128) * 1.4, 0, 255).astype(np.uint8)
    Cb_boost = np.clip(128 + (Cb_upScale.astype(np.float32) - 128) * 1.4, 0, 255).astype(np.uint8)

    # merge split arrays back together and revert to BGR color model
    merged = cv2.merge([Y_final, Cr_boost, Cb_boost])
    processed_frame = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    # ------------------------------------------------------------------------------------------

    """
    # horiz stack frames to compare, used to output processed and original footage side by side for testing
    # not need for final out but usefull for compasion testing, used to make dataset
    raw_upScale = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    cv2.putText(raw_upScale, "RAW", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(processed_frame, "RESTORED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    comparison = np.hstack([raw_upScale, processed_frame])
    out.write(comparison)
    """

    # put restored frame back in video
    out.write(processed_frame)
    frame_count += 1

    # update percentage timer, video were taking long time to procress so this is console output to but sure everythin in processing fine
    if frame_count % 100 == 0:
        percent = (frame_count / total_frames) * 100
        print(f"Progress: {frame_count}/{total_frames} frames ({percent:.1f}%)")

# release the files to close write privillage
rawFootage.release()
out.release()
print("Video saved successfully.")