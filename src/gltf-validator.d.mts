declare module 'gltf-validator' {
  type ValidationOptions = {
    uri?: string;
    format?: 'glb' | 'gltf';
    writeTimestamp?: boolean;
    maxIssues?: number;
    ignoredIssues?: readonly string[];
    onlyIssues?: readonly string[];
    severityOverrides?: Readonly<Record<string, number>>;
    externalResourceFunction?: (uri: string) => Promise<Uint8Array>;
  };

  const validator: {
    version(): string;
    supportedExtensions(): readonly string[];
    validateBytes(bytes: Uint8Array, options?: ValidationOptions): Promise<unknown>;
    validateString(json: string, options?: ValidationOptions): Promise<unknown>;
  };
  export default validator;
}
