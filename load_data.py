import os

import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
from keras.utils import np_utils
from sklearn.model_selection import train_test_split
from config import inputsize, train_data, train_split
import numpy as np
import time
import utils
from augument import get_more_images_v1, get_scaled_imgs

def one_hot_encode(y):
    # one hot encode outputs
    y = np_utils.to_categorical(y)
    num_classes = y.shape[1]
    return y, num_classes


def load_datasets(dataset=train_data, inputsize=inputsize):
    X = []
    y = []
    label = os.listdir(dataset)
    for image_label in label:
        images = os.listdir(os.path.join(dataset, image_label))
        for image in tqdm(images):
            path = os.path.join(dataset + image_label + '/', image)
            img = cv2.imread(path)
            if img is not None:
                img = cv2.resize(img, inputsize)
                img = np.asarray(img)
                X.append(img)
                y.append(label.index(image_label))

    X = np.asarray(X)
    y = np.asarray(y)
    # one hot encode
    y, num_class = one_hot_encode(y)
    return X, y, num_class

def get_data_size(dataset):
    total = 0
    label = os.listdir(dataset)
    for image_label in label:
        images = os.listdir(os.path.join(dataset, image_label))
        total += len(images)
    return total

def clean_inc_angle(self):
    ind = np.where(self.inc_angle > 0)
    self.X_train = self.X_train[ind[0]]
    if 'is_iceberg' in self.json_data.keys():
        self.labels = self.labels[ind[0]]

def train_test_split(X_train, labels, inc_angle, split_pct):
    trainImg, valImg, trainLabel, valLabel, trainAngle, valAngle = train_test_split(X_train,
                                                                                    labels,
                                                                                    inc_angle,
                                                                                    random_state=1,
                                                                                    train_size=split_pct)
    return trainImg, valImg, trainLabel, valLabel, trainAngle, valAngle

def train_test_more_images(X_train, labels, inc_angle, split_pct):
    trainImg, valImg, trainLabel, valLabel, trainAngle, valAngle = train_test_split(X_train, labels, inc_angle, split_pct)

    trainImg_more = get_more_images_v1(trainImg)
    valImg_more = get_more_images_v1(valImg)

    trainLabel_more = np.concatenate([trainLabel, trainLabel, trainLabel])
    valLabel_more = np.concatenate([valLabel, valLabel, valLabel])

    trainAngle_more = np.concatenate([trainAngle, trainAngle, trainAngle])
    valAngle_more = np.concatenate([valAngle, valAngle, valAngle])

    return trainImg_more, valImg_more, trainLabel_more, valLabel_more, trainAngle_more, valAngle_more

def get_data(csv):

    df_train = pd.read_json(csv)
    Xtrain = get_scaled_imgs(df_train)
    Ytrain = np.array(df_train['is_iceberg'])

    df_train.inc_angle = df_train.inc_angle.replace('na', 0)
    idx_tr = np.where(df_train.inc_angle > 0)

    Ytrain = Ytrain[idx_tr[0]]
    Xtrain = Xtrain[idx_tr[0], ...]
    Xinc = df_train.inc_angle[idx_tr[0]]

    # trainImg, valImg, trainLabel, valLabel, trainAngle, valAngle = train_test_more_images(Xtrain, Ytrain, Xinc, train_split)
    # return trainImg, valImg, trainLabel, valLabel, trainAngle, valAngle
    Xtrain = get_more_images_v1(Xtrain)
    Xinc = np.concatenate((Xinc, Xinc, Xinc))
    Ytrain = np.concatenate((Ytrain, Ytrain, Ytrain))
    return Xtrain, Ytrain, Xinc