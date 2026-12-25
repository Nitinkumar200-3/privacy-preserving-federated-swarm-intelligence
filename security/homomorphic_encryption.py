import tenseal as ts


class HomomorphicEncryption:

    def __init__(self):
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 40, 40, 60]
        )

        self.context.global_scale = 2**40
        self.context.generate_galois_keys()

    def encrypt_weights(self, weights):
        encrypted = ts.ckks_vector(
            self.context,
            weights
        )
        return encrypted

    def decrypt_weights(self, encrypted_weights):
        return encrypted_weights.decrypt()

    def aggregate_weights(self, encrypted_updates):
        result = encrypted_updates[0]

        for update in encrypted_updates[1:]:
            result += update

        return result