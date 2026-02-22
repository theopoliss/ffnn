import numpy as np
import pandas as pd
import matplotlib as plt

class NeuralNetwork:
    def __init__(self, n_input, n_hidden, n_output, lr, task_type):
        np.random.seed(0)
        self.W1 = np.random.uniform(-0.01, 0.01, (n_input, n_hidden))
        self.b1 = np.random.uniform(-0.01, 0.01, (1, n_hidden))
        self.W2 = np.random.uniform(-0.01, 0.01, (n_hidden, n_output))
        self.b2 = np.random.uniform(-0.01, 0.01, (1, n_output))
        self.lr = lr
        if task_type == "classification":
            self.classification = True
        else:
            self.classification = False

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        return self.Z2

    def relu(self, Z):
        return np.maximum(0, Z)

    def softmax(self, Z):
        Z2_max = np.max(Z, axis=1, keepdims=True)
        Z2_stable = Z - Z2_max
        exp_Z = np.exp(Z2_stable)
        P = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        return P

    def cross_entropy_loss(self, P, Y):
        return -np.mean(np.sum(Y * np.log(P + 1e-15), axis=1)) # add tiny num to avoid log(0)

    def mse_loss(self, Z, Y):
        return np.mean((Y - Z) ** 2)

    def backward(self, X, Y):
        batch_size = X.shape[0]
        if self.classification:
            P = self.softmax(self.Z2)
            dZ2 = P - Y
        else:
            dZ2 = 2 * (self.Z2 - Y) / self.Z2.shape[1]
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (self.Z1 > 0)

        dW2 = self.A1.T @ dZ2 / batch_size
        db2 = np.sum(dZ2, axis=0) / batch_size
        dW1 = X.T @ dZ1 / batch_size
        db1 = np.sum(dZ1, axis=0) / batch_size

        # update weights
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, Y, epochs=10, batch_size=32):
        losses = []
        for epoch in range(epochs):
            # shuffle data
            indices = np.random.permutation(X.shape[0])
            X_shuffled = X[indices]
            Y_shuffled = Y[indices]

            epoch_losses = []

            # split into batches of 32
            for i in range(0, X_shuffled.shape[0], batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                Y_batch = Y_shuffled[i:i+batch_size]

                Z = self.forward(X_batch)
                if self.classification:
                    P = self.softmax(Z)
                    loss = self.cross_entropy_loss(P, Y_batch)
                else:
                    loss = self.mse_loss(Z, Y_batch)
                epoch_losses.append(loss)

                self.backward(X_batch, Y_batch)

            losses.append(np.mean(epoch_losses))

    def evaluate(self, X, Y):
        Z = self.forward(X)
        if self.classification:
            P = self.softmax(Z)
            loss = self.cross_entropy_loss(P, Y)
            accuracy = np.mean(np.argmax(P, axis=1) == np.argmax(Y, axis=1))
            return loss, accuracy
        else:
            loss = self.mse_loss(Z, Y)
            return loss
