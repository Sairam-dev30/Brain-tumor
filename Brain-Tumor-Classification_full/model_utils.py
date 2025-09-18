import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50
from tensorflow.keras.models import Model

def build_custom_cnn(input_shape=(224,224,3), num_classes=4):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inp, outputs=out, name='custom_cnn')
    return model

def build_transfer_model(base_name='efficientnet', input_shape=(224,224,3), num_classes=4, trainable_layers=20):
    inputs = layers.Input(shape=input_shape)
    if base_name.lower() == 'efficientnet':
        base = EfficientNetB0(weights='imagenet', include_top=False, input_tensor=inputs)
    elif base_name.lower() == 'mobilenet':
        base = MobileNetV2(weights='imagenet', include_top=False, input_tensor=inputs)
    elif base_name.lower() == 'resnet':
        base = ResNet50(weights='imagenet', include_top=False, input_tensor=inputs)
    else:
        raise ValueError('Unknown base_name')

    base.trainable = True
    if trainable_layers is not None:
        for layer in base.layers[:-trainable_layers]:
            layer.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=inputs, outputs=outputs, name=f'{base_name}_transfer')
    return model

def compile_model(model, lr=1e-4):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
