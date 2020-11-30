import cv2
import numpy as np
import pandas as pd


def get_more_images_v1(imgs):
    vert_flip_imgs = []
    hori_flip_imgs = []

    for i in range(0, imgs.shape[0]):
        a = imgs[i, :, :, 0]
        b = imgs[i, :, :, 1]
        c = imgs[i, :, :, 2]

        av = cv2.flip(a, 1)
        ah = cv2.flip(a, 0)
        bv = cv2.flip(b, 1)
        bh = cv2.flip(b, 0)
        cv = cv2.flip(c, 1)
        ch = cv2.flip(c, 0)

        vert_flip_imgs.append(np.dstack((av, bv, cv)))
        hori_flip_imgs.append(np.dstack((ah, bh, ch)))

    v = np.array(vert_flip_imgs)
    h = np.array(hori_flip_imgs)

    more_images = np.concatenate((imgs, v, h))

    return more_images

def get_more_images_v2(imgs):
    more_images = []
    vert_flip_imgs = []
    hori_flip_imgs = []
    cent_flip_imgs = []

    for i in range(0, imgs.shape[0]):
        a = imgs[i, :, :, 0]
        b = imgs[i, :, :, 1]
        c = imgs[i, :, :, 2]

        av = cv2.flip(a, 1)
        ah = cv2.flip(a, 0)
        ac = cv2.flip(a, -1)

        bv = cv2.flip(b, 1)
        bh = cv2.flip(b, 0)
        bc = cv2.flip(b, -1)

        cv = cv2.flip(c, 1)
        ch = cv2.flip(c, 0)
        cc = cv2.flip(c, -1)

        vert_flip_imgs.append(np.dstack((av, bv, cv)))
        hori_flip_imgs.append(np.dstack((ah, bh, ch)))
        cent_flip_imgs.append(np.dstack((ac, bc, cc)))

    v = np.array(vert_flip_imgs)
    h = np.array(hori_flip_imgs)
    c = np.array(cent_flip_imgs)

    more_images = np.concatenate((imgs, v, h, c))

    return more_images

def median_filter(self):
    for i in range(self.X_train.shape[0]):
        self.X_train[i, :, :, 0] = cv2.medianBlur(self.X_train[i, :, :, 0], 3)
        self.X_train[i, :, :, 1] = cv2.medianBlur(self.X_train[i, :, :, 1], 3)
        self.X_train[i, :, :, 2] = cv2.medianBlur(self.X_train[i, :, :, 2], 3)

def get_scaled_imgs(df):
    imgs = []

    for i, row in df.iterrows():
        #make 75x75 image
        band_1 = np.array(row['band_1']).reshape(75, 75)
        band_2 = np.array(row['band_2']).reshape(75, 75)
        band_3 = band_1 + band_2 # plus since log(x*y) = log(x) + log(y)

        # Rescale
        a = (band_1 - band_1.mean()) / (band_1.max() - band_1.min())
        b = (band_2 - band_2.mean()) / (band_2.max() - band_2.min())
        c = (band_3 - band_3.mean()) / (band_3.max() - band_3.min())

        imgs.append(np.dstack((a, b, c)))

    return np.array(imgs)