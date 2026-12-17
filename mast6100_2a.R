# R 4.6.2 is the version being used

# Loading packages to be used

library("tidyverse")
# to assist with data analysis

library("MASS")
# for LDA and QDA

library("randomForest")
# for the section on random forests

library("e1071")
# for svm section

library("keras")
# for deep learning

# All part numbers correspond with sections of the Word report

#############################################################################################################################################################
# PART 1: Intro, Cleaning and EDA ###########################################################################################################################
#############################################################################################################################################################

# Cleaning

tcc=read.csv("WA_Fn-UseC_-Telco-Customer-Churn.csv",header=T,na.strings="?") # reads dataset and shortens name to tcc
dim(tcc)          # 7043 observations and 21 variables                                      
names(tcc)                  

sum(duplicated(tcc)) # no duplicate rows

sum(is.na(tcc))    # counts missing observations - there are 11 in this data
colSums(is.na(tcc)) # checks which columns missing observations are in
# All 11 are in the TotalCharges column

tcc=na.omit(tcc)  # I have taken the decision to remove rows with missing observations due to the small proportion of them
dim(tcc)  # data now has 7032 observations

tcc$Churn = ifelse(tcc$Churn == "Yes", 1, 0)  # converts target variable to a binary variable where yes is 1 and no is 0

tcc$customerID <- NULL  # removes customer ID as it is unique and not a predictor
dim(tcc)  # check if removal was successful - there are now 20 variables

sum(duplicated(tcc)) # now 22 duplicate rows after removing customer ID
# these are different customers with the same information
# these rows will be kept in the data

# EDA

summary(tcc)

# Based on the summary, the mean of Churn is 0.2658
# This means that 26.58% churned and 73.42% did not

# I am choosing to focus my analysis on predictors related to charges, tenure and contracts.

# Boxplots for the impact of numerical predictors on Churn

# Tenure
ggplot(tcc, aes(x = as.factor(Churn), y = tenure))+geom_boxplot()

tcc %>%                                    
  group_by(Churn) %>%                      
  summarise(                               
    median = median(tenure),       
    Q1 = quantile(tenure, 0.25),   
    Q3 = quantile(tenure, 0.75),   
    IQR = IQR(tenure))         

######################################
# A tibble: 2 × 5
#Churn median    Q1    Q3   IQR
#<dbl>  <int> <dbl> <dbl> <dbl>
#    0     38    15    61    46
#    1     10     2    29    27
#######################################

# MonthlyCharges
ggplot(tcc, aes(x = as.factor(Churn), y = MonthlyCharges))+geom_boxplot()

tcc %>%                                    
  group_by(Churn) %>%                      
  summarise(                               
    median = median(MonthlyCharges),       
    Q1 = quantile(MonthlyCharges, 0.25),   
    Q3 = quantile(MonthlyCharges, 0.75),   
    IQR = IQR(MonthlyCharges)) 

#######################################
# A tibble: 2 × 5
#Churn median    Q1    Q3   IQR
#<dbl>  <dbl> <dbl> <dbl> <dbl>
#    0   64.4  25.1  88.5  63.4
#    1   79.6  56.2  94.2  38.1
#######################################

# TotalCharges
ggplot(tcc, aes(x = as.factor(Churn), y = TotalCharges))+geom_boxplot()

tcc %>%                                    
  group_by(Churn) %>%                      
  summarise(                               
    median = median(TotalCharges),       
    Q1 = quantile(TotalCharges, 0.25),   
    Q3 = quantile(TotalCharges, 0.75),   
    IQR = IQR(TotalCharges)) 

cor(tcc$tenure,tcc$MonthlyCharges)  # 0.2469 (4dp)
cor(tcc$tenure,tcc$TotalCharges)    # 0.8259 (4dp)

# Non numeric data

# In the mini project, I used group_by and summarise from dplyr but these return an error.
# I have found aggregate which does the same thing without any errors.

aggregate(Churn ~ Contract, data = tcc, FUN = mean) # calculate churn rate for contract

#        Contract      Churn
#1 Month-to-month 0.42709677
#2       One year 0.11277174
#3       Two year 0.02848665

aggregate(Churn ~ PaperlessBilling, data = tcc, FUN = mean) # churn rate for paperless billing

#  PaperlessBilling     Churn
#1               No 0.1637570
#2              Yes 0.3358925

aggregate(Churn ~ PaymentMethod, data = tcc, FUN = mean) # churn rate for payment method

#              PaymentMethod     Churn
#1 Bank transfer (automatic) 0.1673152
#2   Credit card (automatic) 0.1525312
#3          Electronic check 0.4528541
#4              Mailed check 0.1920200


#############################################################################################################################################################
# PART 2: GLM Fitting: Logistic Regression ##################################################################################################################
#############################################################################################################################################################

set.seed(6100)

train = sample(1:nrow(tcc), 0.8*nrow(tcc))  # creating a new set of training data (a vector with a sample of 80% of observations)

traindata = tcc[train, ] # creating the training data set
testdata = tcc[-train, ] # creating the test data set (all observations that are not in the training data)

# fitting logistic regression
glm.fits = glm(Churn ~ tenure + MonthlyCharges +                  
                 TotalCharges + Contract + PaperlessBilling + PaymentMethod,
               data = traindata,                                    
               family = binomial)  

summary(glm.fits)   # outputs results for LR

################################################################################
#Call:
#  glm(formula = Churn ~ tenure + MonthlyCharges + TotalCharges + 
#        Contract + PaperlessBilling + PaymentMethod, family = binomial, 
#      data = traindata)

#Coefficients:
#                                        Estimate Std. Error z value Pr(>|z|)    
#  (Intercept)                          -1.461e+00  1.744e-01  -8.379  < 2e-16 ***
#  tenure                               -5.344e-02  6.665e-03  -8.019 1.07e-15 ***
#  MonthlyCharges                        1.973e-02  2.141e-03   9.215  < 2e-16 ***
#  TotalCharges                          2.161e-04  7.472e-05   2.893  0.00382 ** 
#  ContractOne year                     -9.215e-01  1.149e-01  -8.020 1.06e-15 ***
#  ContractTwo year                     -1.713e+00  1.854e-01  -9.239  < 2e-16 ***
#  PaperlessBillingYes                   4.353e-01  8.100e-02   5.374 7.71e-08 ***
#  PaymentMethodCredit card (automatic) -1.257e-01  1.258e-01  -0.999  0.31762    
#  PaymentMethodElectronic check         4.808e-01  1.035e-01   4.647 3.37e-06 ***
#  PaymentMethodMailed check            -1.543e-01  1.255e-01  -1.229  0.21894    
#---
#  Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1

#(Dispersion parameter for binomial family taken to be 1)

#Null deviance: 6536.2  on 5624  degrees of freedom
#Residual deviance: 4817.4  on 5615  degrees of freedom
#AIC: 4837.4

#Number of Fisher Scoring iterations: 6
################################################################################

exp(coef(glm.fits))  # log odds

#(Intercept)                               tenure 
#0.2320150                            0.9479595 
#MonthlyCharges                         TotalCharges 
#1.0199230                            1.0002162 
#ContractOne year                     ContractTwo year 
#0.3979194                            0.1803373 
#PaperlessBillingYes PaymentMethodCredit card (automatic) 
#1.5453518                            0.8818545 
#PaymentMethodElectronic check            PaymentMethodMailed check 
#1.6173853                            0.8570054 

test_churn=testdata[ ,20]

test.probs=predict(glm.fits,testdata,type="response")  # type=response ensures probabilities are between 0 and 1

test.pred = rep(0, nrow(testdata))    # creates a vector of zeros to store the predictions
test.pred[test.probs > 0.5] = 1       # any customer with churn probability > 0.5 is predicted to churn

table(test.pred, test_churn)          # creates a confusion matrix for the predictions


#        test_churn
#test.pred   0   1
#        0 922 181
#        1 122 182

#############################################################################################################################################################
# PART 3: LDA and QDA #######################################################################################################################################
#############################################################################################################################################################

# fitting LDA model
lda.fit = lda(Churn ~ tenure + Contract + PaperlessBilling + PaymentMethod + MonthlyCharges + TotalCharges, data = traindata)                           

lda.fit  # outputs results

#################################################################################################
#Call:
#  lda(Churn ~ tenure + Contract + PaperlessBilling + PaymentMethod + 
#        MonthlyCharges + TotalCharges, data = traindata)

#Prior probabilities of groups:
#  0         1 
#0.7322667 0.2677333 

#Group means:
#  tenure ContractOne year ContractTwo year PaperlessBillingYes
#0 37.70187        0.2539451       0.31682447           0.5379947
#1 18.08433        0.0876494       0.02788845           0.7516600
#PaymentMethodCredit card (automatic) PaymentMethodElectronic check PaymentMethodMailed check
#0                            0.2498179                     0.2520029                 0.2493324
#1                            0.1215139                     0.5810093                 0.1620186
#MonthlyCharges TotalCharges
#0       61.40532     2574.058
#1       74.56381     1538.999

#Coefficients of linear discriminants:
#  LD1
#tenure                               -0.0055432629
#ContractOne year                     -0.7579274368
#ContractTwo year                     -0.6593596002
#PaperlessBillingYes                   0.3062383250
#PaymentMethodCredit card (automatic) -0.0720911646
#PaymentMethodElectronic check         0.5029462789
#PaymentMethodMailed check            -0.0990878889
#MonthlyCharges                        0.0266562367
#TotalCharges                         -0.0003203022
#################################################################################################

lda.pred=predict(lda.fit, testdata)  # makes LDA predictions

lda.class=lda.pred$class      # extracts the model's predictions
table(lda.class,testdata$Churn) # creates confusion matrix

##################
#lda.class   0   1
#        0 907 179
#        1 137 184
##################

# fitting QDA model
qda.fit = qda(Churn ~ tenure + Contract + PaperlessBilling + PaymentMethod + MonthlyCharges + TotalCharges, data = traindata)                       

qda.fit  # outputs results

#################################################################################################
#Call:
#  qda(Churn ~ tenure + Contract + PaperlessBilling + PaymentMethod + 
#        MonthlyCharges + TotalCharges, data = traindata)

#Prior probabilities of groups:
#  0         1 
#0.7322667 0.2677333 

#Group means:
#  tenure ContractOne year ContractTwo year PaperlessBillingYes
#0 37.70187        0.2539451       0.31682447           0.5379947
#1 18.08433        0.0876494       0.02788845           0.7516600
#PaymentMethodCredit card (automatic) PaymentMethodElectronic check PaymentMethodMailed check
#0                            0.2498179                     0.2520029                 0.2493324
#1                            0.1215139                     0.5810093                 0.1620186
#MonthlyCharges TotalCharges
#0       61.40532     2574.058
#1       74.56381     1538.999
#################################################################################################

qda.pred=predict(qda.fit, testdata)  # makes QDA predictions

qda.class=qda.pred$class        # extracts predictions
table(qda.class,testdata$Churn) # creates confusion matrix

#qda.class   0   1
#        0 706  68
#        1 338 295

#############################################################################################################################################################
# PART 4: Tree Based Methods ################################################################################################################################
#############################################################################################################################################################

# making new data frames with only the relevant predictor columns for the tree based method

newtest = testdata[, c(
  "tenure",
  "Contract",
  "PaperlessBilling",
  "PaymentMethod",
  "MonthlyCharges",
  "TotalCharges", "Churn"
)]

newtrain = traindata[, c(
  "tenure",
  "Contract",
  "PaperlessBilling",
  "PaymentMethod",
  "MonthlyCharges",
  "TotalCharges", "Churn"
)]

set.seed(1)

# fitting the random forest with m = 2
tcc.rf = randomForest(as.factor(Churn) ~ ., data = newtrain, mtry = 2, importance = TRUE)

tcc.rf    # displays output

####################################################################################################
#Call:
#  randomForest(formula = as.factor(Churn) ~ ., data = newtrain,      mtry = 2, importance = TRUE) 
#Type of random forest: classification
#Number of trees: 500
#No. of variables tried at each split: 2

#OOB estimate of  error rate: 20.6%
#Confusion matrix:
#  0   1 class.error
#0 3674 445   0.1080359
#1  714 792   0.4741036
####################################################################################################

rf_pred = predict(tcc.rf, newdata = newtest) # creates churn predictions

# Confusion matrix for random forest
table(rf_pred, churn = newtest$Churn)

#######################
#         churn
#rf_pred     0   1
#        0 911 175
#        1 133 188
#######################

#############################################################################################################################################################
# PART 5: SVM ###############################################################################################################################################
#############################################################################################################################################################

set.seed(2)

# format data for SVM: churn needs to be a factor
svm.train = data.frame(Churn = as.factor(newtrain$Churn),newtrain[,-7])

# tuning gamma and cost for SVM
tune.out = tune(svm, Churn~.,data = svm.train, kernel ="radial", ranges=list(gamma = c(0.01, 0.1, 0.5, 1, 2), cost = c(0.1, 1, 10, 100)))

print(tune.out$best.parameters)

# fitting the SVM with radial kernel
svmfit = svm(Churn ~ .,data = svm.train,kernel = "radial",gamma = 0.5,cost = 10)

summary(svmfit)  # displays output

##################################################################################################
#Call:
#  svm(formula = Churn ~ ., data = svm.train, kernel = "radial", gamma = 0.5, cost = 10)


#Parameters:
#  SVM-Type:  C-classification 
#SVM-Kernel:  radial 
#cost:  10

#Number of Support Vectors:  2562

#( 1174 1388 )


#Number of Classes:  2 

#Levels: 
#  0 1
#######################################################################

svm_pred = predict(svmfit,newtest)  # creates predictions

table(svm_pred,churn=newtest$Churn) # confusion matrix

####################
#        churn
#svm_pred   0   1
#       0 908 165
#       1 136 198
####################

#############################################################################################################################################################
# PART 6: Neural Network ##################################################################################################################
#############################################################################################################################################################

# neural network code based on the section 10 lab from ISLR (page 454)

tensorflow::set_random_seed(5, disable_gpu = TRUE)   # base R seed function does not work with tensorflow so this does

# converts churn to factor with values 0 and 1
newtrain$Churn = factor(newtrain$Churn, levels = c("0", "1"))   
newtest$Churn = factor(newtest$Churn, levels = c("0", "1"))

# converts predictors into numeric for the neural network to work
x_train = model.matrix(Churn ~ . - 1, data = newtrain)  
x_test = model.matrix(Churn ~ . - 1, data = newtest)

# converting from factor to numeric. -1 is to make values 0 and 1
y_train = as.numeric(newtrain$Churn) - 1
y_test = as.numeric(newtest$Churn) - 1

set.seed(4)

# validation sample used to monitor model performance in training
ival = sample(seq(along=y_train), 560) # choose approximately 10%

# fitting the neural network 
nn_model = keras_model_sequential() |>
  layer_dense(units = 16, activation = "relu",      # first hidden layer, 16 neurons with ReLU
              input_shape = c(ncol(x_train))) |>
  layer_dense(units = 16, activation = "relu") |>   # second hidden layer
  layer_dense(units = 1, activation = "sigmoid")    # output layer with sigmoid

# compile the neural network (optimisation)
nn_model %>% compile(
  optimizer = "rmsprop",
  loss = "binary_crossentropy",
  metrics = c("accuracy")
)

set.seed(5)

# train the neural network without the validation observations
history = nn_model %>% fit(
  x_train[-ival, ],
  y_train[-ival],
  epochs = 20,               # train the model for 20 epochs
  batch_size = 128,          # process 128 observations per batch
  validation_data = list(    # evaluate after each epoch
    x_train[ival, ],
    y_train[ival]
  )
)

# plots loss and accuracy functions
plot(history)
  
nn_prob = as.vector(predict(nn_model, x_test)) # predicted probabilities

nn_pred = ifelse(nn_prob >= 0.5, 1, 0)  # predicted outcomes with threshold 0.5

pred = factor(nn_pred, levels = c(0, 1))  
actual = factor(y_test, levels = c(0, 1))

table(pred,actual)  # confusion matrix

#################
#    actual
#pred   0   1
#   0 879 160
#   1 165 203
#################
  
  
  
  
  
  
