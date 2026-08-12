import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    GlobalAveragePooling2D,
    Dense,
    Dropout
)
from tensorflow.keras.regularizers import l2


def create_model():

    model = Sequential([

        Input(shape=(224,224,3)),

        # Block 1
        Conv2D(
            32,
            (3,3),
            activation="relu",
            padding="same",
            kernel_regularizer=l2(0.0005)
        ),

        BatchNormalization(),

        MaxPooling2D(2,2),

        # Block 2
        Conv2D(
            64,
            (3,3),
            activation="relu",
            padding="same",
            kernel_regularizer=l2(0.0005)
        ),

        BatchNormalization(),

        MaxPooling2D(2,2),

        # Block 3
        Conv2D(
            128,
            (3,3),
            activation="relu",
            padding="same",
            kernel_regularizer=l2(0.0005)
        ),

        BatchNormalization(),

        MaxPooling2D(2,2),

        GlobalAveragePooling2D(),

        Dense(
            128,
            activation="relu",
            kernel_regularizer=l2(0.0005)
        ),

        Dropout(0.5),

        Dense(1, activation="sigmoid")

    ])

    print("="*60)
    print("FOREST FIRE CNN MODEL (Improved Version)")
    print("="*60)

    model.summary()

    return model