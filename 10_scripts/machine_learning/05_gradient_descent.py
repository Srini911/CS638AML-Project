import numpy as np
from scipy.special import expit


class FastLectureLogisticRegression:

    def __init__(
        self,
        lambda_=1.0,
        max_iter=200000,
        tol=1e-6
    ):

        self.lambda_ = lambda_
        self.max_iter = max_iter
        self.tol = tol

    def cost(self, X, y, regularized=False):

        z = X @ self.w + self.b

        loss = np.mean(
            np.logaddexp(0, z) - y * z
        )

        if regularized:

            loss += (
                self.lambda_ / (2 * len(y))
            ) * np.dot(self.w, self.w)

        return float(loss)

    def fit(self, X, y):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        m, n = X.shape




        if n > m:

            Q, R = np.linalg.qr(
                X.T,
                mode="reduced"
            )

            Z = np.ascontiguousarray(R.T)

        else:

            Q = None
            Z = np.ascontiguousarray(X)

        d = Z.shape[1]

        self.optimization_dimensions_ = d



        theta = np.zeros(d + 1)

        def objective(t):

            w = t[:-1]
            b = t[-1]

            z = Z @ w + b

            return float(
                np.mean(
                    np.logaddexp(0, z) - y * z
                )
                + self.lambda_ / (2 * m)
                * np.dot(w, w)
            )

        def gradient(t):

            w = t[:-1]
            b = t[-1]

            error = expit(Z @ w + b) - y

            dw = (
                Z.T @ error
                + self.lambda_ * w
            ) / m

            db = np.mean(error)

            return np.r_[dw, db]

        L = (
            np.linalg.eigvalsh(
                Z @ Z.T + 1.0
            )[-1] / (4 * m)
            + self.lambda_ / m
        )

        alpha = 1.0 / max(L, 1e-12)

        self.cost_history = []

        self.converged_ = False

        value = objective(theta)

        g = gradient(theta)

        self.cost_history.append(value)

        for iteration in range(self.max_iter):

            grad_norm = np.linalg.norm(g)

            if grad_norm < self.tol:
                break




            trial_alpha = alpha

            accepted = False

            for _ in range(60):

                candidate = theta - trial_alpha * g

                candidate_cost = objective(candidate)

                if (
                    candidate_cost
                    <= value
                    - 1e-4 * trial_alpha
                    * grad_norm ** 2
                    + 1e-15
                ):

                    accepted = True
                    break

                trial_alpha *= 0.5

            if not accepted:

                print("Line search stopped.")
                break

            g_new = gradient(candidate)

            s = candidate - theta
            r = g_new - g

            curvature = np.dot(s, r)

            if curvature > 0:

                alpha = np.clip(
                    np.dot(s, s) / curvature,
                    1e-12,
                    1e12
                )

            else:

                alpha = trial_alpha

            theta = candidate

            value = candidate_cost

            g = g_new

            if (iteration + 1) % 100 == 0:

                self.cost_history.append(value)

        self.n_iter_ = iteration + 1



        self.w = (
            Q @ theta[:-1]
            if Q is not None
            else theta[:-1]
        )

        self.b = float(theta[-1])



        error = expit(X @ self.w + self.b) - y

        dw = (
            X.T @ error
            + self.lambda_ * self.w
        ) / m

        db = np.mean(error)

        self.gradient_norm_ = float(
            np.sqrt(np.dot(dw, dw) + db ** 2)
        )

        self.converged_ = (
            self.gradient_norm_ < self.tol
        )

        self.final_cost_ = self.cost(
            X, y,
            regularized=True
        )

        self.cost_history.append(
            self.final_cost_
        )

        return self

    def decision_function(self, X):

        return X @ self.w + self.b

    def predict_proba(self, X):

        p = expit(self.decision_function(X))

        return np.column_stack([1 - p, p])

    def predict(self, X):

        return (
            self.decision_function(X) >= 0
        ).astype(int)

