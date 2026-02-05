import tensorflow as tf
from src.utils.metrics import dice_coefficient, iou_score
from src.models.losses import hybrid_loss


def train_model(
    model,
    train_gen,
    val_gen,
    epochs,
    learning_rate,
    steps_per_epoch,
    validation_steps,
    callbacks
):

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss=hybrid_loss,
        metrics=["binary_accuracy", dice_coefficient]
    )

    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    return history
