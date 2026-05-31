FROM tensorflow/tensorflow:2.15.0

WORKDIR /app
COPY train.py .
CMD ["python", "train.py"]