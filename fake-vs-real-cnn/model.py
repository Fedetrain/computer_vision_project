"""Model definition: a 5-block CNN with an optional hand-written self-attention layer."""

import tensorflow as tf
from tensorflow.keras import layers, regularizers


class SelfAttention(tf.keras.layers.Layer):
    """Single-head scaled dot-product self-attention, written from scratch.

    Adapted from the classic MultiHeadSelfAttention block by keeping only what a
    standard attention mechanism needs: three dense projections (Query, Key,
    Value), a scaled dot-product score matrix, a softmax and a weighted sum of
    the values.

    Input shape:  (batch, seq_len, embed_dim)
    Output shape: (batch, seq_len, embed_dim)
    """

    def __init__(self, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim

        # Dense projections producing the Query, Key and Value matrices.
        self.query_dense = layers.Dense(embed_dim)
        self.key_dense = layers.Dense(embed_dim)
        self.value_dense = layers.Dense(embed_dim)

    def call(self, inputs):
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)

        # Attention scores: dot product between Query and the transposed Key.
        scores = tf.matmul(query, key, transpose_b=True)

        # Scale by sqrt(d_k) to keep the softmax in a numerically stable range.
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_scores = scores / tf.math.sqrt(dim_key)

        weights = tf.nn.softmax(scaled_scores, axis=-1)

        # Output: values weighted by the attention distribution.
        return tf.matmul(weights, value)

    def get_config(self):
        # Required so that a saved .keras model can be deserialized again.
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim})
        return config


def build_model(input_shape=(224, 224, 3), use_attention: bool = False) -> tf.keras.Model:
    """5 conv blocks -> (optional self-attention) -> dense head -> sigmoid.

    L2 regularization is applied only to the deepest conv blocks and to the first
    dense layer: regularizing every layer pushed the network into underfitting,
    regularizing none of them into overfitting.
    """
    inputs = tf.keras.Input(shape=input_shape)

    x = layers.Conv2D(16, (3, 3), padding="valid")(inputs)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(32, (3, 3), padding="valid")(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(64, (3, 3), padding="valid")(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(64, (3, 3), padding="valid", kernel_regularizer=regularizers.l2(2e-4))(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(128, (3, 3), padding="valid", kernel_regularizer=regularizers.l2(2e-4))(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)

    if use_attention:
        # Flatten the 5x5 spatial grid into a 25-token sequence of 128-d vectors
        # and let every location attend to every other one.
        x = layers.Reshape((-1, 128))(x)
        x = SelfAttention(embed_dim=128)(x)

    x = layers.Flatten()(x)

    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(16, activation="relu")(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs)


CUSTOM_OBJECTS = {"SelfAttention": SelfAttention}
