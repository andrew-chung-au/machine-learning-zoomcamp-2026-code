# Homework 10: Kubernetes and Model Serving

Below are my answers to the homework questions.

This homework deploys the lead-scoring API from Homework 5 to a local Kubernetes cluster created with `kind`.

---

## 1. Local container prediction

**Answer:**  
- `0.770`

---

## 2. Environment check

**Answer:** 
- `kind version 0.33.0`
- `Client Version: v1.36.1`
- `Kustomize Version: v5.8.1`

---

## 3. Kubernetes primitives

**Answer:**  
- `Pod`

---

## 4. Default Kubernetes service type

**Answer:**  
- `ClusterIP`

---

## 5. Load the local Docker image

**Answer:**  
- `kind load docker-image`

---

## 6. Deployment container port

**Answer:**  
- `9696`

---

## 7. Service selector

**Answer:**  
- `app: subscription`

---

## 8. HPA maximum replicas

**Answer:**  
- `3`

---

## 9. Describe one practical idea you took from this module

**Answer:**  
- `A Service doesn't point at pods by name. It finds them through a label selector, app: subscription, which must match the labels in the Deployment's pod template. That makes pods replaceable: when Kubernetes restarts or scales them, the Service keeps routing to whichever pods carry the label.`

---