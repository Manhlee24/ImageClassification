import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from jinja2.optimizer import optimize

# Load and split the Fashion-MNIST dataset
(x_train, y_train), (x_test, y_test)= tf.keras.datasets.fashion_mnist.load_data()
# Normalize data to the range [0,1]
x_train, x_test = x_train/255.0, x_test /255.0

#Class labels
class_names= ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker','Bag', 'Ankle boot']

#Display some sample images for visualization
plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(x_train[i], cmap=plt.cm.binary)
    plt.xlabel(class_names[y_train[i]])
# plt.show()

model = tf.keras.Sequential([
    #Input layer: flatten 2D images (28x28) into a 1D vector (784)
    #This is how we feed raw data into the network
    tf.keras.layers.Flatten(input_shape=(28,28)),

    #Hidden layer: 128 neurons, using ReLU activation function
    #This layer learns complex features from the data
    tf.keras.layers.Dense(128, activation='relu'),

    #Output layer: 10 neurons corresponding to 10 product categories
    #Using Softmax activation to convert outputs into probabilities for each class
    tf.keras.layers.Dense(10, activation="softmax")
])

#Compile the model
model.compile(optimizer='adam', #optimization algorithm
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy']
              )
#train model
#The network will go through the training process 10 times (epochs)
history= model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test))

#display training history plots
plt.figure(figsize=(12,4))

#Accuracy plot
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label="Training Accuracy")
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend()

# plt.show()

# Evaluate performance on the test dataset
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print('\nTest accuracy:', test_acc)

# Predict a random image
img_index = np.random.randint(0, len(x_test))
img = x_test[img_index]
img = (np.expand_dims(img, 0))  # Expand dimensions to match input shape

predictions_single = model.predict(img)
predicted_class = np.argmax(predictions_single[0])

print(f'\nImage number {img_index} has the true label: {class_names[y_test[img_index]]}')
print(f'The model predicts it as: {class_names[predicted_class]}')

plt.imshow(x_test[img_index], cmap=plt.cm.binary)
plt.title(f'True: {class_names[y_test[img_index]]} | Predicted: {class_names[predicted_class]}')
plt.show()