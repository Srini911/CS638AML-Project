import numpy as np

from scipy.special import expit
from sklearn.svm import SVC







class LectureLogisticRegression:

    def __init__(
        self,
        lambda_=1.0,
        max_iter=20000,
        tol=1e-6
    ):

        self.lambda_ = lambda_
        self.max_iter = max_iter
        self.tol = tol

    def cost(self, X, y, regularized=False):

        m = len(y)

        z = X @ self.w + self.b


        loss = np.mean(
            np.logaddexp(0, z) - y * z
        )

        if regularized:

            loss += (
                self.lambda_ / (2 * m)
            ) * np.sum(self.w ** 2)

        return float(loss)

    def fit(self, X, y):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        m, n = X.shape

        self.w = np.zeros(n)
        self.b = 0.0




        row_gram = X @ X.T + 1.0

        largest_eigenvalue = np.linalg.eigvalsh(
            row_gram
        )[-1]

        L = (
            largest_eigenvalue / (4 * m)
            + self.lambda_ / m
        )

        self.alpha = 1.0 / max(L, 1e-12)

        self.cost_history = []
        self.converged_ = False

        for iteration in range(self.max_iter):

            z = X @ self.w + self.b

            h = expit(z)

            error = h - y

            dw = (
                X.T @ error
                + self.lambda_ * self.w
            ) / m

            db = np.mean(error)

            gradient_norm = np.sqrt(
                np.dot(dw, dw) + db ** 2
            )

            if iteration % 100 == 0:

                self.cost_history.append(
                    self.cost(
                        X, y,
                        regularized=True
                    )
                )

            if gradient_norm < self.tol:

                self.converged_ = True
                break



            self.w -= self.alpha * dw
            self.b -= self.alpha * db

        self.n_iter_ = iteration + 1

        self.final_cost_ = self.cost(
            X, y,
            regularized=True
        )

        return self

    def decision_function(self, X):

        return X @ self.w + self.b

    def predict_proba(self, X):

        p = expit(self.decision_function(X))

        return np.column_stack([1 - p, p])

    def predict(self, X):

        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)








class LectureLinearSVM:

    def __init__(self, C=1.0):

        self.C = C

        self.model = SVC(
            kernel="linear",
            C=C,
            class_weight=None,
            tol=1e-6,
            max_iter=100000
        )

    def fit(self, X, y):

        self.model.fit(X, y)

        self.w = self.model.coef_.ravel()
        self.b = float(self.model.intercept_[0])

        self.converged_ = (
            self.model.fit_status_ == 0
        )

        return self

    def decision_function(self, X):

        return self.model.decision_function(X)

    def predict(self, X):

        return self.model.predict(X)

    def cost(self, X, y, regularized=False):



        y_signed = 2 * np.asarray(y) - 1

        scores = self.decision_function(X)

        hinge = np.maximum(
            0,
            1 - y_signed * scores
        )

        if regularized:

            return float(
                self.C * np.sum(hinge)
                + 0.5 * np.sum(self.w ** 2)
            )

        return float(np.mean(hinge))
