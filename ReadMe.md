Email detection model 

This model predicts whether the email you got is either ham or spam 

I got the dataset from kaggle.com 

I first checked whether the target column had values other than spam and ham
it had one so i removed it and only kept ham and spam 

Split the target and feartures variables using train test split 

Vectorize the traning data using TD-IDF vectorizer
Fit and transform the traning data and only transform the test data to prevent data leakage 

Naive Bayes model was used as it works great with text and it works as a baseline model 

See the confusion matrix to check how the model performed 
It perfomed pretty well as the shown by the F1 matrix
The precision is found to be (966)/(966+27) which is equal to 0.97


