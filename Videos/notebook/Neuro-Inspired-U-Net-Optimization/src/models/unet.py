import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Conv2DTranspose,
    BatchNormalization, Activation, Dropout, concatenate
)
from tensorflow.keras.models import Model


def conv_block(x, filters, kernel_size=3, dropout=0.0):
    x = Conv2D(filters, kernel_size, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv2D(filters, kernel_size, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    if dropout > 0:
        x = Dropout(dropout)(x)

    return x


def build_unet(
    input_shape=(256, 256, 3),
    num_classes=1,
    base_filters=32,
    depth=4,
    dropout=0.1
):
    """
    Research-grade configurable U-Net
    """

    inputs = Input(shape=input_shape)

    skips = []
    x = inputs

    # Encoder
    for i in range(depth):
        filters = base_filters * (2 ** i)
        x = conv_block(x, filters, dropout=dropout)
        skips.append(x)
        x = MaxPooling2D((2, 2))(x)

    # Bottleneck
    filters = base_filters * (2 ** depth)
    x = conv_block(x, filters, dropout=dropout)

    # Decoder
    for i in reversed(range(depth)):
        filters = base_filters * (2 ** i)
        x = Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding="same")(x)
        x = concatenate([x, skips[i]])
        x = conv_block(x, filters, dropout=dropout)

    # Output
    outputs = Conv2D(num_classes, (1, 1), activation="sigmoid")(x)

    model = Model(inputs, outputs, name="Research_U-Net")

    return model
