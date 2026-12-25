from security.homomorphic_encryption import HomomorphicEncryption

he = HomomorphicEncryption()

# Simulate weights from two edge devices
client_1_weights = [0.2, 0.4, 0.1]
client_2_weights = [0.4, 0.6, 0.3]

# Encrypt both clients' weights
encrypted_1 = he.encrypt_weights(client_1_weights)
encrypted_2 = he.encrypt_weights(client_2_weights)

# Aggregate encrypted weights
aggregated = he.aggregate_weights([
    encrypted_1,
    encrypted_2
])

# Decrypt aggregated result
result = he.decrypt_weights(aggregated)

print("Client 1 weights:", client_1_weights)
print("Client 2 weights:", client_2_weights)
print("Encrypted aggregation result:", result)