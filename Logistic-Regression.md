Logistic Regression, a classification algorithm, approaches for predicting qualitative responses
Types of classifiers: logistic regression, linear discriminant anlysis or quadratic discriminant analysis, k-nearest neighbors (clustering)

We use logistic regression rather then linear because dummy variables cannot accurately simulate qualitative responses with more than two levels. 

Logistic Regression: 
*models the probability that Y belongs to a particular category  P<sub>r</sub>(eyes = blue |color)

**logistic function** 
we must use a f() that returns b/w 0,1 for x
![logistic function](https://lh6.googleusercontent.com/xTwRBiJ7Oo68ErIX_YNAeECzjg9gh-WDry2PFZFjEh5Eif_ExMFrhtKCP2D3JzlNEXlHUw)

this is what produces the s shaped curve we see in the activation 

*maximum likelihood method used to predict B<sub>0</sub> + B<sub>1</sub> value (0-1) likelihood func: 
![likelihood function](https://lh4.googleusercontent.com/PdglIKoXiMg8eG-XlGZGYJVnzIgmN9y1vxaxa9dv6FAHIwJI7hyngxKSLrXqKRbH8tDNlr_g_Ypvj9VDHGlmt3ZvxCb1prj1fDBkOEPe8rguewdzmw=w1175)

in logistic regression increasing x by one unit changes the log odds by B<sub>1</sub>
in linear regression B<sub>1</sub> gives the avg change in Y associated with one unit increase in X

There is not a straight line relationship between p(x) and x





