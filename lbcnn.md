# lbcnn.LBC
This is a class from which local binary convolutional layers inherit.

[source](https://github.com/PedroAntonioFS/lbcnn/blob/dev/lbcnn.py)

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