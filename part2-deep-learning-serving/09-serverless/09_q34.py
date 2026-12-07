from PIL import Image

from lambda_function import INPUT_NAME, OUTPUT_NAME, prepare_image, session

image = Image.open("sample.jpeg").convert("RGB")
tensor = prepare_image(image)

print("Q3 first R value:", round(float(tensor[0, 0, 0, 0]), 3))

output = session.run([OUTPUT_NAME], {INPUT_NAME: tensor})[0]
print("Q4 probability:  ", round(float(output.reshape(-1)[0]), 3))