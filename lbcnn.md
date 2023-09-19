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