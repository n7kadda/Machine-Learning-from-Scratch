# Mathematical Foundations of Simple Linear Regression

## Model and objective

For observations $(x_i,y_i)$, the model is $y_i=wx_i+b+\epsilon_i$, with prediction $\hat y_i=wx_i+b$ and residual $e_i=y_i-\hat y_i$.

$$J(w,b)=\frac1n\sum_i(wx_i+b-y_i)^2$$

## Ordinary Least Squares derivation

Differentiate the objective:

$$\frac{\partial J}{\partial w}=\frac2n\sum_i x_i(wx_i+b-y_i)$$

$$\frac{\partial J}{\partial b}=\frac2n\sum_i(wx_i+b-y_i)$$

Setting both derivatives to zero yields the normal equations:

$$w\sum_i x_i^2+b\sum_i x_i=\sum_i x_iy_i$$

$$w\sum_i x_i+nb=\sum_i y_i$$

The second equation gives $b=\bar y-w\bar x$. Substitution into the first gives

$$w(\sum_i x_i^2-n\bar x^2)=\sum_i x_iy_i-n\bar x\bar y$$

Therefore,

$$\boxed{w=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2}}$$

$$\boxed{b=\bar y-w\bar x}$$

The slope is covariance divided by variance when both use consistent normalisation. The fitted line passes through $(\bar x,\bar y)$. A constant feature makes the slope non-identifiable.

## Gradient Descent

At each iteration compute

$$dw=\frac2n\sum_i x_i(\hat y_i-y_i),\quad db=\frac2n\sum_i(\hat y_i-y_i)$$

and simultaneously update

$$w_{t+1}=w_t-\alpha dw_t,\quad b_{t+1}=b_t-\alpha db_t$$

Convergence is declared when $\sqrt{dw^2+db^2}\leq\tau$. Reaching the iteration limit does not necessarily imply convergence.

## Convexity and learning rate

$$H=\frac2n\begin{pmatrix}\sum_i x_i^2&\sum_i x_i\\\sum_i x_i&n\end{pmatrix}$$

Its determinant is $4\operatorname{Var}(X)$ using population variance. With nonzero feature variance, the Hessian is positive definite and the objective has a unique global minimum.

Fixed-step GD converges for

$$0<\alpha<\frac2{\lambda_{\max}(H)}$$

## Standardisation and coefficient conversion

$$z=\frac{x-\mu_{train}}{\sigma_{train}}$$

For a nonconstant standardised training feature, mean zero and population variance one imply $H=2I$. Its condition number is one, the stable learning rate interval is $(0,1)$, and $\alpha=0.5$ reaches the optimum in one update in exact arithmetic for this particular objective.

If $\hat y=w_z z+b_z$, substituting the transformation gives

$$w=\frac{w_z}{\sigma},\qquad b=b_z-\frac{w_z\mu}{\sigma}$$

Use training statistics for both training and testing transformations.

## Worked example

| x | y | x − mean(x) | y − mean(y) | Product | Squared x deviation |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | -2 | -2 | 4 | 4 |
| 2 | 4 | -1 | 0 | 0 | 1 |
| 3 | 5 | 0 | 1 | 0 | 0 |
| 4 | 4 | 1 | 0 | 0 | 1 |
| 5 | 5 | 2 | 1 | 2 | 4 |
| Total | | | | 6 | 10 |

The means are $\bar x=3$ and $\bar y=4$. Thus $w=6/10=0.6$ and $b=4-0.6(3)=2.2$.

$$\boxed{\hat y=0.6x+2.2}$$

| x | Actual | Predicted | Residual |
|---:|---:|---:|---:|
| 1 | 2 | 2.8 | -0.8 |
| 2 | 4 | 3.4 | 0.6 |
| 3 | 5 | 4.0 | 1.0 |
| 4 | 4 | 4.6 | -0.6 |
| 5 | 5 | 5.2 | -0.2 |

$$MAE=3.2/5=0.64$$

$$MSE=2.4/5=0.48$$

$$RMSE=\sqrt{0.48}\approx0.6928$$

$$R^2=1-2.4/6=0.6$$

For the first GD update starting at zero with learning rate 0.01, the gradients are $dw=-26.4$ and $db=-8$, giving $w=0.264$ and $b=0.08$.

## Statistical assumptions

Classical regression considers linear conditional mean, zero conditional error mean, independence, constant error variance and (for exact classical inference under additional assumptions) normal errors. Normality and homoscedasticity are not required simply to calculate OLS. For nonconstant targets, training OLS with one predictor and an intercept satisfies $R^2=r_{XY}^2$; this does not generally hold on held-out data.

## Complexity

OLS training takes $O(n)$ time; batch GD takes $O(kn)$ for k iterations. Prediction on m observations takes $O(m)$. Both learn two scalar parameters; GD additionally stores its loss history.

[Return to Simple Linear Regression](../README.md)
