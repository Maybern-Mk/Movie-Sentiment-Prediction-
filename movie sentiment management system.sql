Use movie_sentiment_management_system

Select * from Users

EXEC sp_rename 'Users.text', 'review', 'COLUMN';

Alter Table Users Add  Predict varchar(100)

Update Users set Predict = Case when label=1 then 'Positive' else 'Negetive' end;

Select COUNT(Predict) from Users where Predict='Positive'

Select COUNT(Predict) from Users where Predict='Negetive'



