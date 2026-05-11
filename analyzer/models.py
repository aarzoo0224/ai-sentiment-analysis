from django.contrib.auth.models import User
from django.db import models

class ReviewHistory(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    review_text = models.TextField()
    sentiment = models.CharField(max_length=20)
    confidence = models.FloatField()
    model_used = models.CharField(max_length=20)
    created_at = models.DateTimeField(auto_now_add=True)

class CSVUpload(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    file_name = models.CharField(max_length=255)
    uploaded_at = models.DateTimeField(auto_now_add=True)

class CSVPrediction(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    upload = models.ForeignKey(CSVUpload, on_delete=models.CASCADE)

    review_text = models.TextField()
    sentiment = models.CharField(max_length=20)
    confidence = models.FloatField()
    model_used = models.CharField(max_length=10)

    created_at = models.DateTimeField(auto_now_add=True)
