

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

