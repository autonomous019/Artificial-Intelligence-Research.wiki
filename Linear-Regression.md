Code Example: [Linear Regression Using Python](https://gist.github.com/autonomous019/6f622d2ed023b604c0a9d525db48ab5d)

### Definition of Statistical Learning  
* a set of approaches for estimating f, f is estimated for prediction and inference
* how to estimate f: parametric (paramaterization) vs. non-parametric (featureless)



### Linearity
![](https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Linear_regression.svg/220px-Linear_regression.svg.png)

In statistics, linear regression is a linear approach to modelling the relationship between a scalar response and one or more explanatory variables. The case of one explanatory variable is called simple linear regression. For more than one explanatory variable, the process is called multiple linear regression. Wikipedia

 When you plot data points on a graph and then draw line indicating their average on that graph 
you are making a linear approximation of the distribution on that graph of a data points.  
The formulation for such a process is given:

**y = mx + b**

 y is the temperature in Celsius—the value we're trying to predict.
 m is the slope of the line.
 x is the number of chirps per minute—the value of our input feature.
 b is the y-intercept.

in machine learning, you'll write the equation for a model slightly differently:

**y'= b + w<sub>1</sub>x<sub>1</sub>**

y' is the predicted label (a desired output).
b is the bias (the y-intercept), sometimes referred to as .
w is the weight of feature 1. Weight is the same concept as the "slope"  in the traditional equation of a line.
x is a feature (a known input).


A linear regression model with two predictor variables can be expressed with the following equation:

Y = B<sub>0</sub> + B<sub>1</sub>*X<sub>1</sub> + B<sub>2</sub>*X<sub>2</sub> + e.

The variables in the model are:

Y, the response variable;
X<sub>1</sub>, the first predictor variable;
X<sub>2</sub>, the second predictor variable; and
e, the residual error, which is an unmeasured variable.
The parameters in the model are:

B<sub>0</sub>, the Y-intercept;
B<sub>1</sub>, the first regression coefficient; and
B<sub>2</sub>, the second regression coefficient.
One example would be a model of the height of a shrub (Y) based on the amount of bacteria in the soil (X<sub>1</sub>) and whether the plant is located in partial or full sun (X<sub>2</sub>). Y is the dependent variable you are trying to predict, X1, X2 and so on are the independent variables you are using to predict it, b1, b2 and so on are the coefficients or multipliers that describe the size of the effect the independent variables are having on your dependent variable Y

### Models
A model defines the relationship between features and label.  Two phases of a model's life:

* Training means creating or learning the model. That is, you show the model labeled examples and enable the model to gradually learn the relationships between features and label.

* Inference means applying the trained model to unlabeled examples. That is, you use the trained model to make useful predictions (y'). For example, during inference, you can predict medianHouseValue for new unlabeled examples.

### Prediction Accuracy and Model Interpretability 

* flexibility vs. restrictiveness
* if interested in inference, restrictivemodels are much more interpretable, linear regression is less interpretable, non-linear methods i.e. SVM with non-linear kernels are even less interpretable. 

### Supervised vs. Unsupervised Learning 
* supervised w/ Labels  linear regression (quantitative [val,int,num])
* A label is the thing we're predicting—the y variable in simple linear regression. The label could be the future price of wheat, the kind of animal shown in a picture, the meaning of an audio clip, or just about anything.
* unsupervised w/o Labels classification/categorization (qualitative [text,varchar,char])
one example of Unsupervised learning is clustering (K-Means). Cluster analysis- ascertain on the basis of X<sub>1</sub>...X<sub>n</sub>, whether the observations fall into relatively distinct groups. 
* semi-supervised- some instances have labels others do not.

### Variables (Features, Parameters, Coefficients)
* A feature is an input variable—the x variable in simple linear regression. A simple machine learning project might use a single feature, while a more sophisticated machine learning project could use millions of features
* either quantitative/regression (num) or qualitative/classification (text) 
Exceptions: least square linear regression is used with quantitative responses, logistic regression is used with qualitative (two-class or binary response: male, female; it estimates class probabilities, it can be thought of as a regression method as well. 
* whether the predictors are qualitative or quantitative is considered less important

### Loss and Measuring Quality of Fit
Training a model simply means learning (determining) good values for all the weights and the bias from labeled examples. In supervised learning, a machine learning algorithm builds a model by examining many examples and attempting to find a model that minimizes loss; this process is called empirical risk minimization.

* Loss is the penalty for a bad prediction. That is, loss is a number indicating how bad the model's prediction was on a single example. If the model's prediction is perfect, the loss is zero; otherwise, the loss is greater. The goal of training a model is to find a set of weights and biases that have low loss, on average, across all examples

* In order to eval the performance of a statistical learning method on a given data set, we need a measure, we need to quantify the extent to which the predicted response value for a given observation is close to the true response value for that observation. 

Regression Eval Metrics: 
MEA- Mean Absolute Error, is the mean of the abs err.
MSE- Mean Squared Error, mean of the squared errors
RMSE- sq.rt. of the MSE

### Gradient Descent
A typical definition of gradient descent is:

> Gradient descent is a first-order iterative optimization algorithm for finding the minimum of a function. To find a local minimum of a function using gradient descent, one takes steps proportional to the negative of the gradient (or approximate gradient) of the function at the current point. If, instead, one takes steps proportional to the positive of the gradient, one approaches a local maximum of that function; the procedure is then known as gradient ascent. Wikipedia

However, to a mechanic this is still obtuse.  

![gradient descent diagram](https://developers.google.com/machine-learning/crash-course/images/GradientDescentNegativeGradient.svg)

The gist of gradient descent is that you want to find the lowest point in the line, the arc of descent/ascent, like the creek bed in the forest: water always finds the lowest point to run along, the local minimum. What you are seeking in dealing with gradient descent is to find a piece of gold in the creek you need to step along the creek, if you step to far you will run right past it if you go to slow, it will take forever.  This stepping through the creek is what is known as the 'learning rate' or 'step size'.  The sweet spot, or goldilocks zone, is the point where there is a low value to loss vs weights.  You are trying to find that spot but not overshoot it.  If the bottom of the arc is large, then your learning rate can be larger, if the gradient of the arc is steep then a small learning rate is needed.  

### Hyperparameters

Hyperparameters are the knobs that programmers tweak in machine learning algorithms. Most machine learning programmers spend a fair amount of time tuning the learning rate. Iterations is another important hyperparameter in linear regression. It is important not to confuse hyperparameters with model features (also known as parameters).  A very good explanation of hyperparameters is given by Xavier Amatriain  :  
> In machine learning, we use the term hyperparameter to distinguish from standard model parameters. So, it is worth to first understand what those are.

> A machine learning model is the definition of a mathematical formula with a number of parameters that need to be learned from the data. That is the crux of machine learning: fitting a model to the data. This is done through a process known as model training. In other words, by training a model with existing data, we are able to fit the model parameters.

> However, there is another kind of parameters that cannot be directly learned from the regular training process. These parameters express “higher-level” properties of the model such as its complexity or how fast it should learn. They are called hyperparameters. Hyperparameters are usually fixed before the actual training process begins.

> So, how are hyperparameters decided? That is probably beyond the scope of this question, but suffice to say that, broadly speaking, this is done by setting different values for those hyperparameters, training different models, and deciding which ones work best by testing them.

> So, to summarize. Hyperparameters:

> Define higher level concepts about the model such as complexity, or capacity to learn.
> Cannot be learned directly from the data in the standard model training process and need to be predefined.
> Can be decided by setting different values, training different models, and choosing the values that test better
> Some examples of hyperparameters:

> * Number of leaves or depth of a tree
> * Number of latent factors in a matrix factorization
> * Learning rate (in many models)
> * Number of hidden layers in a deep neural network
> * Number of clusters in a k-means clustering
https://www.quora.com/What-are-hyperparameters-in-machine-learning (accessed 2/6/2019)

### The Bias-Variance Trade off
In order to min the expected error, we need to select a statistical learning method that simultaneously achieves low variance and low bias.  
* variance- refers to the error that is introduced by approximating a real-life problem, by a much simpler model.  For example, linear regression assumed that there is a linear relationship between Y and X<sub>1</sub>, X<sub>2</sub>,...X<sub>n</sub>.  It is unlikely any real-life problem truly has such a simple linear relationship. 
* As a general rule, as we use more flexible methods,the variance will increase and the bias decrease. The relative rate of change of these two quantities determines whether thhe test MSE increases or decreases.  As we increase the flexibility of a class of methods, the bias tends to mutually decrease faster than the variance increases.  Consequently, the expected test MSE declines.  Howeve at some point increasing flexibility has little impact on the bias but starts to significantly increase the variance.  When this happens the MSE increases. 

The relationship b/w bias, variance + MSE is known as bias-variance trade off. 

> Bayes' Theorem: describes the probability of an event, based on prior knowledge of conditions that might be related to the event.  One of the many applications of Bayes' Theorem is Bayesian inference, a particular approach to statistical inference.  When applied, the probs involved in Bayes' theorem may have diff. prob. interpretations. With the Bayesian probability interpretation the theorem expresses how a subjective degree of belief should rationally change to account for availability of related evidence.

Simple Linear Regression- predicts a quantitative response Y on the basis of a single predictor variable X, assumes linear relationship 
* Y &asymp; &beta;<sub>0</sub> + &beta;<sub>1</sub>X  (Y approximately equals beta 0 plus beta 1, times X) 
  sales &asymp; &beta;<sub>0</sub> + &beta;<sub>1</sub>xTV ads
  constants: &beta;<sub>0</sub>- intercept |  &beta;<sub>1</sub>- slope  of the linear model, together known as model coefficients or parameters
* then compute future sales on the basis of future TV ads
y&#x302; = &beta;<sub>0</sub> + &beta;<sub>1</sub>X  where y&#x302; (predicted y) indicates a prediction of Y on thhe basis X = x

### RSS-residual sum of squares 
residual- e<sub>i</sub> = Y<sub>i</sub> - Y<sub>i</sub> in iterator i
this is the difference between the i observed response value and the i predicted response value in the iteration i

the least squares approach chooses &beta;<sub>0</sub> + &beta;<sub>1</sub> to min. RSS

**Bias-Unbiased** 

if we use the mean (avg) of the sample &#956;&#x302; to estimate &#956; this estimate is unbiased, in the sense that on average,we expect &#956;&#x302; = &#956;,meaning on one set of observations y<sub>1</sub>,...y<sub>n</sub>  &#956;&#x302; might overestimate, with another set of observations it might underestimate, but with an average of a large volue of observations it is more accurate. 

**The quality of a linear regression model fit is made using:** 

a. RSE -residual standard error (smaller the RSE val the better)

b. R<sup>2</sup> static- takes the form of a proportion val 0-1 is independent of the scale of Y, used more in multiple linear regression. 

**Questions in relation to Multiple Linear Regression**

1. Is there a relationship b/w the response and the predictors? 

In simple linear regression B<sub>i</sub>=0 gives a true relationship b/w r + p; in multiple Linear Regression w/ p predictors ask if all regression coefficients are 0. 

Test the null hypothesis H<sub>0</sub>: &beta;<sub>1</sub>=&beta;<sub>2</sub>=...=&beta;<sub>p</sub>=0
using the F-statistic, when not a relationship b/w r+p value should be close to 1, else greater than 1 a large F-statistic suggests at least one coefficient ie. &beta; is related to the predictor (sales)
works well for small n of coefficients

2. Deciding on Important Variables

after determining the F-statistic and p-value, we interogate the p-values more.  It is often the case that the r is only related to a small subset of p-values (predictors)

variable selection- the task of determining which predictors are associated with the response in order to fit only those predictors to a single model. 
    
Measures of Fit in Variable selection
    
use methods Mallow's C<sub>p</sub>; Akaike information criterion (AIC); Bayesian Information Criterion (BIC); adjusted R<sup>2</sup> these are used for small p numbers

for large p totals we need an automated and efficient approach to shoose a smaller set of models to consider: 

Forward Selection- begin with null model (intercept but no ps); then add p simmple linear regression and add to null lmodel the variable with lowest RSS.  We then add the var with lowest RSS for new model, repeat till termination condition. 

Backward selection- begin with all vars in model then remove based on var with largest p-value if p>n don't use. 

Mixed selection- start with no vars in model like Forward, if at any point the p-value for one of the vars in the model rises above a threshold, it is removed.  Continue till the model has good low p-value and all variables outside the model would have a large p-value if added to the model. 

3. Model Fit, use RSE and R<sup>2</sup>

4.  Predictions

3 Kinds of uncertainty associated with prediction
a. coefficient estimates are the least square plane which is only an estimate for the true population regression plane.  The innacuracy in the coefficient estimates is related to the reducible error.  We can compute a confidence interval in order to determine how close Y will be to f(X)

b. in practice assuming a linear model for f(x) is almost always an approximation of reality, model bias-when we use a linear model,we are in fact estimating the best linear approximation to the true surface, ignoring the real topo for linear approx

c. even if wel new f(x) the response value cannot be predicted perfectly because of the random error (&epsilon;), the irreducible error. 

how will Y vary from Y- this is prediction intervals which are wider then confidence intervals, because they include the reducible error [f(x) estimate]and the uncertainty how each individual point will differ from the population regression plane (the irreducible error). 

confidence interval is used to quantify the average of all points of Y. 

Dummy variable are used to replace text with num in qualitative data (i.e. male,female to 0,1) use only with binary choices or in other words don't use linear regression for categories. 
    
**Additive and Linear**

Two of the most important assumptions state that the relationship between p+r are additive and linear. 

additive- the effect of changes in a predictor X<sub>j</sub> on the response Y is independent of the value of the other predictors P<sub>i</sub>

linear- that the change in the response Y due to one-unit  change in X<sub>j</sub> is contant regardless of the val of X<sub>j</sub> 

there are methods that can be used to lessen additiveness and linearity.

### A Recipe for a Linear Regression Algorithm

Code Example: [Linear Regression Using Python](https://gist.github.com/autonomous019/6f622d2ed023b604c0a9d525db48ab5d)


* train test split of data
* create and train the model
* fit the data
* evaluate our model, checking coefficients and see how we interpret them
* check coefficients, relate to each feature in datasset
* predictions
* check metrics





### Potential Problems of Linear Regression

**1. Non-linearity of the r-p relationships**
if the true relationship is far from linear, then virtually all of the conclusions that we draw from the fit are questionable, thus the prediction accuracy can be reduced.

Residual plots are a tool to detect non-linearity if the residual plots indicate th a there are non-linear associations in the data, then a simple approach is to use a non-linear transformation of the predictors; logX, sq. rt of X and X<sup>2</sup> in the regression model.

**2. Correlation of Error Terms**

important assumption in linear regression is that error terms &epsilon;<sub>1</sub>,&epsilon;<sub>2</sub>...,&epsilon;<sub>n</sub> are uncorrelated.  If there is correlation then the estimated standard error with underestimate the true standard error.  Often occurs in time series data which is detectable through tracking (sim values for i) in adjacent residuals. 

**3. Non-Constant Variance of Error Terms**

Another important assumption of the linear regression model is that the error terms have a constant variance, The standard errors, confidence intervals, and hypothesis tests associated with the linear model rely upon this assumption.

But often they are non-constant

Use heteroscedasticity to identify a funnel shape in the residual plot, the magnitude of the residuals increase with the fitted values. Fix: transform the response Y using a concave function logY or sq.rt of Y which reduces heteroscedasticity. 

**4.Outliers**

An outlier is a point forwhich y, is far from the val predicted by the model residual plots identify outliers we can plot the studentized residuals- computed by dividing each residual e, by it's estimated standard error.  Possible outliers have a value of >3, if outliers is data recording error, remove it.

**5. High Leverage Points**

observations with high leverage have an unusual value for predictor x.  They have high impact on the estimated regression line.  Leverage statistics is used to compute an observations leverage.   

**6. Collinearity**

2 or more predictor vars are closely related to each other.  The presence of collinearity can pose problems in the regression context, sinceit can be difficult to seperate out the individual effects of collinear variables on the response.  Collinearity reduces the accuracy of the estimates of the regression coefficients it causesthe standard error for &beta;&#x302; to increase.  The hypothesis test- the probability of correctly detectinga non-zero coefficient- is reduced.
Detection: look at correlation matrix of the predictors- a large value means collinearity for multicollinearity assess the variance inflation factor (VIF). As a rule a VIF val > 5 = bad. 


