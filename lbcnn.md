# lbcnn.LBCSubLayer
This is a class from which local binary convolutional sub-layers inherit.

[source](https://github.com/PedroAntonioFS/lbcnn/blob/dev/lbcnn.py#L29-L54)

Inherits From: [ABC](https://docs.python.org/3/library/abc.html?highlight=abc#abc.ABC)

~~~python
lbcnn.LBCSubLayer()
~~~

# lbcnn.TestSubLayer
This is a test class of a local binary convolutional sub-layer.

[source](https://github.com/PedroAntonioFS/lbcnn/blob/dev/lbcnn.py#L15-L18)

Inherits From: [LBCSubLayer](https://github.com/PedroAntonioFS/lbcnn/wiki/lbcnn#lbcnnlbcsublayer)

~~~python
lbcnn.TestSubLayer()
~~~

# lbcnn.SubLayerLBC2D
Generic 2D local binary convolutional sub-layer.

[source](https://github.com/PedroAntonioFS/lbcnn/blob/dev/lbcnn.py#L15-L18)

Inherits From: [LBCSubLayer](https://github.com/PedroAntonioFS/lbcnn/wiki/lbcnn#lbcnnlbcsublayer)

~~~python
lbcnn.SubLayerLBC2D(strides=1, padding='SAME')
~~~

Arg|Description
------------------------------------|---------
strides=1       | An integer, "specifying the strides of the convolution along the height and width. Can be a single integer to specify the same value for all spatial dimensions. Specifying any stride value != 1 is incompatible with specifying any dilation_rate value != 1".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
padding='valid' | "One of 'valid' or 'same' (case-insensitive). 'valid' means no padding. 'same' results in padding with zeros evenly to the left/right or up/down of the input. When padding='same' and strides=1, the output has the same size as the input".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>

# lbcnn.LBC
This is a class from which local binary convolutional layers inherit.

[source](https://github.com/PedroAntonioFS/lbcnn/blob/dev/lbcnn.py#L29-L54)

Inherits From: [Layer](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Layer)

~~~python
lbcnn.LBC(
    rank, 
    anchor_weights, 
    kernel_size, 
    sub_layer1, 
    sub_layer2, 
    strides=1, 
    padding='valid', 
    activation='relu', 
    kernel_initializer='glorot_uniform', 
    kernel_regularizer=None, 
    activity_regularizer=None, 
    kernel_constraint=None, 
    trainable=True, 
    name=None, 
    **kwargs
)
~~~

Arg|Description
------------------------------------|---------
rank                                | An integer, specifying the number of dimensions in the convolution.
anchor_weights                      | A numpy array, specifying the anchor weights used in the convolution of the firts sublayer in a local binary convolutional layer (see [this article](https://arxiv.org/abs/1608.06049)).
kernel_size                         | "An integer or tuple/list of 2 integers, specifying the height and width of the 2D convolution window. Can be a single integer to specify the same value for all spatial dimensions".[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
sub_layer1                          | An object of a class that inherits LBCSubLayer, specifying the operation of the first sub-layer.
sub_layer2                          | An object of a class that inherits LBCSubLayer, specifying the operation of the second sub-layer.
strides=1                           | An integer, "specifying the strides of the convolution along the height and width. Can be a single integer to specify the same value for all spatial dimensions. Specifying any stride value != 1 is incompatible with specifying any dilation_rate value != 1".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
padding='valid'                     | "One of 'valid' or 'same' (case-insensitive). 'valid' means no padding. 'same' results in padding with zeros evenly to the left/right or up/down of the input. When padding='same' and strides=1, the output has the same size as the input".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
activation='relu'                   | "Activation function to use. If you don't specify anything, no activation is applied (see [keras.activations](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/activations))".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
kernel_initializer='glorot_uniform' | "Initializer for the kernel weights matrix (see [keras.initializers](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/initializers)). Defaults to 'glorot_uniform'".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
kernel_regularizer=None             | "Regularizer function applied to the kernel weights matrix (see [keras.regularizers](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/regularizers))".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
activity_regularizer=None           | "Regularizer function applied to the output of the layer (its 'activation') (see [keras.regularizers](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/regularizers))".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
kernel_constraint=None              | "Constraint function applied to the kernel matrix (see [keras.constraints](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/constraints))".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Layer)</sup>
trainable=True                      | "Boolean, whether the layer's variables should be trainable".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
name=None                           | "String name of the layer".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>


# lbcnn.LBC2D
2D local binary convolutional layer

[source](https://github.com/PedroAntonioFS/lbcnn/blob/dev/lbcnn.py#L56-L66)

Inherits From: [LBC2D](https://github.com/PedroAntonioFS/lbcnn/wiki/lbcnn#lbcnnlbc)

~~~python
lbcnn.LBC2D(
    anchor_weights, 
    strides=1, 
    padding='valid', 
    kernel_initializer='glorot_uniform', 
    kernel_regularizer=None, 
    activity_regularizer=None, 
    kernel_constraint=None, 
    **kwargs
)
~~~


Arg|Description
------------------------------------|----------------
anchor_weights                      | A numpy array, specifying the anchor weights used in the convolution of the firts sublayer in a local binary convolutional layer (see [this article](https://arxiv.org/abs/1608.06049)).
strides=1                           | An integer, "specifying the strides of the convolution along the height and width. Can be a single integer to specify the same value for all spatial dimensions. Specifying any stride value != 1 is incompatible with specifying any dilation_rate value != 1".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
padding='valid'                     | "One of 'valid' or 'same' (case-insensitive). 'valid' means no padding. 'same' results in padding with zeros evenly to the left/right or up/down of the input. When padding='same' and strides=1, the output has the same size as the input".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
kernel_initializer='glorot_uniform' | "Initializer for the kernel weights matrix (see [keras.initializers](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/initializers)). Defaults to 'glorot_uniform'".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
kernel_regularizer=None             | "Regularizer function applied to the kernel weights matrix (see [keras.regularizers](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/regularizers))".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
activity_regularizer=None           | "Regularizer function applied to the output of the layer (its 'activation') (see [keras.regularizers](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/regularizers))".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
kernel_constraint=None              | "Constraint function applied to the kernel matrix (see [keras.constraints](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/constraints))".<sup>[1](https://www.tensorflow.org/versions/r2.10/api_docs/python/tf/keras/layers/Conv2D#args)</sup>
