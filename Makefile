CC=nvcc
CFLAGS=-std=c++11
TARGET=image_processor

all: build

build:
	$(CC) $(CFLAGS) main.cu -o $(TARGET)

run: build
	./$(TARGET) 10 128 128

clean:
	rm -f $(TARGET) *.ppm
