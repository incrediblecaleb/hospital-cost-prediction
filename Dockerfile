# base image 
FROM python:3.11-slim

# create a folder inside the container and work inside it
WORKDIR /app
# copy content of requirements file into the container
COPY requirements.txt .
#run a command while building the image
RUN pip install --no-cache-dir -r requirements.txt

# copy every other content in the project folder on the laptop into the container and paste into the /app
COPY . .

# documenting the port to use
EXPOSE 8000

# command that runs whe container starts
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]