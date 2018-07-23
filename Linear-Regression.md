

### Definition of Statistical Learning  
* a set of approaches for estimating f, f is estimated for prediction and inference
* how to estimate f: parametric (paramaterization) vs. non-parametric (featureless)

### Prediction Accuracy and Model Interpretability 

* flexibility vs. restrictiveness
* if interested in inference, restrictivemodels are much more interpretable, linear regression is less interpretable, non-linear methods i.e. SVM with non-linear kernels are even less interpretable. 

### Supervised vs. Unsupervised Learning 

* supervised w/ Labels  linear regression (quantitative [val,int,num])
* unsupervised w/o Labels classification/categorization (qualitative [text,varchar,char])
one example of Unsupervised learning is clustering (K-Means). Cluster analysis- ascertain on the basis of X<sub>1</sub>...X<sub>n</sub>, whether the observations fall into relatively distinct groups. 
* semi-supervised- some instances have labels others do not.

### Variables (Features, Parameters, Coefficients)
* either quantitative/regression (num) or qualitative/classification (text) 
Exceptions: least square linear regression is used with quantitative responses, logistic regression is used with qualitative (two-class or binary response: male, female; it estimates class probabilities, it can be thought of as a regression method as well. 
* whether the predictors are qualitative or quantitative is considered less important

### Measuring Quality of Fit
* In order to eval the performance of a statistical learning method on a given data set, we need a measure, we need to quantify the extent to which the predicted response value for a given observation is close to the true response value for that observation. 

Regression Eval Metrics: 
MEA- Mean Absolute Error, is the mean of the abs err.
MSE- Mean Squared Error, mean of the squared errors
RMSE- sq.rt. of the MSE

### The Bias-Variance Trade off
In order to min the expected error, we need to select a statistical learning method that simultaneously achieves low variance and low bias.  
* variance- refers to the error that is introduced by approximating a real-life problem, by a much simpler model.  For example, linear regression assumed that there is a linear relationship between Y and X<sub>1</sub>, X<sub>2</sub>,...X<sub>n</sub>.  It is unlikely any real-life problem truly has such a simple linear relationship. 
* As a general rule, as we use more flexible methods,the variance will increase and the bias decrease. The relative rate of change of these two quantities determines whether thhe test MSE increases or decreases.  As we increase the flexibility of a class of methods, the bias tends to mutually decrease faster than the variance increases.  Consequently, the expected test MSE declines.  Howeve at some point increasing flexibility has little impact on the bias but starts to significantly increase the variance.  When this happens the MSE increases. 
