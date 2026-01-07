import numpy

def cosine_similarity(a,b):
    dot_product = numpy.dot(a,b)

    norm_a = numpy.linalg.norm(a)
    norm_b = numpy.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot_product / (norm_a * norm_b)
