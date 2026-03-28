import tenseal as ts

def create_context():
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60]
    )
    context.global_scale = 2**40
    context.generate_galois_keys()
    context.generate_relin_keys()
    return context


def segment_vector(vector, size):
    return [vector[i:i+size] for i in range(0, len(vector), size)]


def encrypt_segments(context, segments):
    return [ts.ckks_vector(context, seg) for seg in segments]


def decrypt_segments(enc_segments):
    result = []
    for seg in enc_segments:
        result.extend(seg.decrypt())
    return result


# 🔥 FIX (serialization)

def serialize_segments(enc_segments):
    return [seg.serialize() for seg in enc_segments]


def deserialize_segments(context, serialized_segments):
    return [ts.ckks_vector_from(context, seg) for seg in serialized_segments]