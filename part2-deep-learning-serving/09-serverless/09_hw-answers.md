# Homework 9: Serverless Deep Learning

Below are my answers to the homework questions.

---

## 1. ONNX graph output node

**Answer:**
- `output`

---

## 2. Image target size

**Answer:**
- `200x200`

---

## 3. First normalized red-channel value

**Answer:**
- `-1.056`

---

## 4. Local ONNX inference

**Answer:**
- `0.728`

---

## 5. Lambda container base image

**Answer:**
- `public.ecr.aws/lambda/python:3.13`

---

## 6. Invoke the Lambda container

**Answer:**
- `0.728`

---

## 7. Describe one practical idea you took from this module

**Answer:**

- `The practical idea was to test the deployment artifact rather than the model. Running the Lambda image locally and invoking it through the same endpoint the cloud uses means packaging problems surface before deployment, and the handler is exercised exactly as it will be in production.`

---